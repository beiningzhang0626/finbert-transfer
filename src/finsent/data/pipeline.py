"""Data preparation pipeline.

Stage `candidates` (no human input needed):
    load + checksum -> normalize -> exact dedup (PhraseBank, FiQA) -> near-duplicate candidate pairs
    writes data/review/near_dup_review.csv (keeps decisions already filled), exact_duplicate_groups.csv,
    review_summary.md

Stage `finalize`:
    the same steps, then
    [review mode] apply merge decisions: PhraseBank internal, FiQA internal
    FiQA labels (validity, text-type and label agreement, subset flags)
    remove FiQA texts that overlap any PhraseBank sentence (exact, or near-duplicate marked `merge`)
    stratified 80/10/10 splits + train subsets (seed 42)
    writes data/processed/: data_manifest.csv, cleaning_log.csv, excluded.csv, split_stats.csv,
    split_hashes.json, prepare_meta.json
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .. import LABEL2ID
from ..config import PROJECT_ROOT, resolve_path, stable_hash
from ..utils.io import read_csv, read_json, write_csv, write_json, write_text
from ..utils.provenance import environment_snapshot, now_utc
from .dedup import UnionFind, diff_hints, near_dup_pairs
from .fiqa_labels import FiqaLabelConfig, label_group, provisional_summary
from .load_raw import load_fiqa, load_phrasebank, verify_sources
from .manifest import CleaningLog, ExcludedLog, split_stats
from .normalize import make_normalizer, text_hash
from .splits import fraction_column, make_splits, make_subset, split_hashes

REVIEW_FILE = "near_dup_review.csv"
STALE_FILE = "near_dup_review_stale.csv"
EXACT_GROUPS_FILE = "exact_duplicate_groups.csv"
SUMMARY_FILE = "review_summary.md"

SCOPES = ("pb_internal", "fiqa_internal", "fiqa_vs_pb")
DECISIONS = ("merge", "keep")
DECISION_COLUMNS = ["decision", "reason", "reviewer"]
CANDIDATE_COLUMNS = [
    "pair_id", "scope", "id_a", "id_b", "similarity", "label_a", "label_b", "type_a", "type_b",
    "numbers_differ", "negation_differs", "only_in_a", "only_in_b", "text_a", "text_b",
]
REVIEW_COLUMNS = CANDIDATE_COLUMNS + DECISION_COLUMNS
FLAG_COLUMNS = ["is_primary", "is_one_annotation", "is_multi_target_agree"]


class FrozenSplitsError(RuntimeError):
    """Raised when finalize would change splits that were already frozen."""


@dataclass
class Context:
    cfg: dict
    log: CleaningLog
    excluded: ExcludedLog
    group_report: list[dict]
    label_cfg: FiqaLabelConfig
    raw_order: dict[str, int]


# --------------------------------------------------------------------------- loading


def load_inputs(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    checksums = verify_sources(cfg["sources"])
    pbc = cfg["phrasebank"]
    pb = load_phrasebank(pbc["zip_path"], pbc["member"], pbc.get("encoding", "latin-1"))
    expected = pbc.get("expected_count")
    if expected is not None and len(pb) != int(expected):
        raise ValueError(f"PhraseBank has {len(pb)} sentences, expected {expected}")

    records, anns = load_fiqa(cfg["fiqa"]["files"])
    for text_type, n in (cfg["fiqa"].get("expected_records") or {}).items():
        got = int((records["text_type"] == text_type).sum())
        if got != int(n):
            raise ValueError(f"FiQA {text_type}: {got} records, expected {n}")

    norm = make_normalizer(cfg.get("normalization", {}))
    pb["norm"] = pb["text"].map(norm)
    records["norm"] = records["text"].map(norm)
    anns["target_norm"] = anns["target"].map(lambda t: "" if _missing(t) else norm(str(t)))
    return pb, records, anns, checksums


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _label_config(cfg: dict) -> FiqaLabelConfig:
    lo, hi = cfg["fiqa"].get("score_range", [-1.0, 1.0])
    return FiqaLabelConfig(neutral_band=float(cfg["fiqa"].get("neutral_band", 0.1)), score_min=float(lo), score_max=float(hi))


# --------------------------------------------------------------------------- exact dedup


def _report_row(dataset: str, stage: str, texts: list[str], member_ids: list[str], labels: str, action: str) -> dict:
    distinct_other = [t for t in dict.fromkeys(texts[1:]) if t != texts[0]]
    return {
        "dataset": dataset, "stage": stage, "group_id": member_ids[0], "n_members": len(member_ids),
        "member_ids": ";".join(member_ids), "labels": labels, "action": action,
        "text": texts[0], "other_surface_forms": " || ".join(distinct_other),
    }


def pb_exact_stage(pb: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """Merge exact normalized duplicates under the lowest source ID; drop groups whose labels conflict."""
    ctx.log.snapshot("load", "phrasebank", pb, "sentence")
    rows, n_dup, n_conflict = [], 0, 0
    for norm, g in pb.sort_values("order", kind="stable").groupby("norm", sort=False):
        members = g["source_id"].tolist()
        texts = g["text"].tolist()
        labels = sorted(set(g["label"]))
        if len(labels) > 1:
            n_conflict += len(g)
            for sid, text in zip(members, texts):
                ctx.excluded.add(sid, "phrasebank", "exact_dedup", "label_conflict", text, group_id=members[0])
            ctx.group_report.append(_report_row("phrasebank", "exact", texts, members, "|".join(labels), "dropped_label_conflict"))
            continue
        for sid, text in zip(members[1:], texts[1:]):
            n_dup += 1
            ctx.excluded.add(sid, "phrasebank", "exact_dedup", "exact_duplicate", text, merged_into=members[0], group_id=members[0])
        if len(members) > 1:
            ctx.group_report.append(_report_row("phrasebank", "exact", texts, members, labels[0], "merged"))
        rows.append({
            "group_id": members[0], "order": int(g["order"].iloc[0]), "text": texts[0], "norm": norm,
            "label": labels[0], "text_type": "news", "members": tuple(members), "member_norms": (norm,),
        })
    groups = pd.DataFrame(rows).sort_values("order", kind="stable").reset_index(drop=True)
    ctx.log.removed("exact_dedup", "phrasebank", "exact_duplicate", n_dup, "sentence", "merged into the lowest source ID")
    ctx.log.removed("exact_dedup", "phrasebank", "label_conflict", n_conflict, "sentence", "whole duplicate group dropped")
    ctx.log.snapshot("exact_dedup", "phrasebank", groups, "sentence")
    return groups


def fiqa_exact_stage(records: pd.DataFrame, anns: pd.DataFrame, ctx: Context) -> tuple[pd.DataFrame, dict[str, list[dict]]]:
    """Group records with the same normalized text; their annotations are pooled (labels come later)."""
    ctx.log.snapshot("load", "fiqa", records, "record", f"{len(anns)} target-level annotations")
    ann_by_record = {rid: g.to_dict("records") for rid, g in anns.groupby("record_id", sort=False)}
    rows, n_dup = [], 0
    for norm, g in records.sort_values("order", kind="stable").groupby("norm", sort=False):
        members = g["record_id"].tolist()
        texts = g["text"].tolist()
        types = tuple(g["text_type"])
        for rid, text in zip(members[1:], texts[1:]):
            n_dup += 1
            ctx.excluded.add(rid, "fiqa", "exact_dedup", "exact_duplicate_text", text, merged_into=members[0], group_id=members[0])
        if len(members) > 1:
            pooled = [a for rid in members for a in ann_by_record.get(rid, [])]
            ctx.group_report.append(_report_row("fiqa", "exact", texts, members, provisional_summary(pooled, ctx.label_cfg), "merged_annotations_pooled"))
        rows.append({
            "group_id": members[0], "order": int(g["order"].iloc[0]), "text": texts[0], "norm": norm,
            "text_type": types[0] if len(set(types)) == 1 else "mixed", "members": tuple(members),
            "member_types": types, "member_norms": (norm,),
        })
    groups = pd.DataFrame(rows).sort_values("order", kind="stable").reset_index(drop=True)
    ctx.log.removed("exact_dedup", "fiqa", "exact_duplicate_text", n_dup, "record", "annotations pooled under the lowest source ID")
    ctx.log.snapshot("exact_dedup", "fiqa", groups, "text")
    return groups, ann_by_record


# --------------------------------------------------------------------------- near-duplicate candidates


def _candidate(scope: str, a: dict, b: dict, sim: float, label_a: str, label_b: str) -> dict:
    return {
        "pair_id": f"{a['group_id']}__{b['group_id']}", "scope": scope, "id_a": a["group_id"], "id_b": b["group_id"],
        "similarity": round(sim, 4), "label_a": label_a, "label_b": label_b, "type_a": a["text_type"], "type_b": b["text_type"],
        **diff_hints(a["norm"], b["norm"]), "text_a": a["text"], "text_b": b["text"],
    }


def build_candidates(pb_groups: pd.DataFrame, fq_groups: pd.DataFrame, ann_by_record: dict, ctx: Context) -> pd.DataFrame:
    threshold = float(ctx.cfg["dedup"]["similarity_threshold"])
    pbl, fql = pb_groups.to_dict("records"), fq_groups.to_dict("records")
    pb_norms, fq_norms = [g["norm"] for g in pbl], [g["norm"] for g in fql]

    def fq_label(g: dict) -> str:
        return provisional_summary([a for rid in g["members"] for a in ann_by_record.get(rid, [])], ctx.label_cfg)

    rows = []
    for i, j, s in near_dup_pairs(pb_norms, None, threshold):
        rows.append(_candidate("pb_internal", pbl[i], pbl[j], s, pbl[i]["label"], pbl[j]["label"]))
    for i, j, s in near_dup_pairs(fq_norms, None, threshold):
        rows.append(_candidate("fiqa_internal", fql[i], fql[j], s, fq_label(fql[i]), fq_label(fql[j])))
    for i, j, s in near_dup_pairs(fq_norms, pb_norms, threshold):
        rows.append(_candidate("fiqa_vs_pb", fql[i], pbl[j], s, fq_label(fql[i]), pbl[j]["label"]))
    df = pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)
    df["_scope"] = df["scope"].map({s: i for i, s in enumerate(SCOPES)})
    df = df.sort_values(["_scope", "similarity", "pair_id"], ascending=[True, False, True], kind="stable")
    return df.drop(columns="_scope").reset_index(drop=True)


def sync_review_file(cands: pd.DataFrame, review_dir: Path) -> dict[str, int]:
    """Write the review file; decisions already filled for a pair_id are carried over, never overwritten."""
    path = review_dir / REVIEW_FILE
    out = cands.copy()
    for col in DECISION_COLUMNS:
        out[col] = ""
    n_stale = 0
    if path.exists():
        old = read_csv(path, text=True)
        if old["pair_id"].duplicated().any():
            raise ValueError(f"{path} has duplicate pair_id rows; fix them before regenerating")
        old = old.set_index("pair_id")
        for col in DECISION_COLUMNS:
            if col in old.columns:
                out[col] = out["pair_id"].map(old[col]).fillna("")
        stale = old[~old.index.isin(out["pair_id"])]
        if len(stale):
            n_stale = len(stale)
            write_csv(stale.reset_index(), review_dir / STALE_FILE)
    write_csv(out[REVIEW_COLUMNS], path)
    decided = out["decision"].str.strip().str.lower().isin(DECISIONS)
    return {"n_pairs": len(out), "n_decided": int(decided.sum()), "n_stale": n_stale}


def read_decisions(review_dir: Path, cands: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
    """Merge pairs per scope. Every current candidate must carry a merge/keep decision."""
    path = review_dir / REVIEW_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `prepare_data.py --stage candidates` and fill the decision column")
    df = read_csv(path, text=True)
    if df["pair_id"].duplicated().any():
        raise ValueError(f"{path} has duplicate pair_id rows")
    missing = sorted(set(cands["pair_id"]) - set(df["pair_id"]))
    if missing:
        raise ValueError(f"{len(missing)} candidate pairs are not in {path} (e.g. {missing[:3]}); rerun --stage candidates, filled decisions are kept")
    df = df[df["pair_id"].isin(set(cands["pair_id"]))].copy()
    df["decision_norm"] = df["decision"].str.strip().str.lower()
    bad = df[~df["decision_norm"].isin(DECISIONS)]
    if len(bad):
        by_scope = bad["scope"].value_counts().to_dict()
        raise ValueError(f"{len(bad)} pairs in {path} have no valid decision (merge/keep): {by_scope}; first: {bad['pair_id'].head(5).tolist()}")
    merges: dict[str, list[tuple[str, str]]] = {s: [] for s in SCOPES}
    for r in df[df["decision_norm"] == "merge"].itertuples():
        merges[r.scope].append((r.id_a, r.id_b))
    return merges


# --------------------------------------------------------------------------- near-duplicate merging


def _merge_components(groups: pd.DataFrame, merges: list[tuple[str, str]]) -> list[list[dict]]:
    by_id = {g["group_id"]: g for g in groups.to_dict("records")}
    uf = UnionFind(by_id)
    for a, b in merges:
        uf.union(a, b)
    return [sorted((by_id[c] for c in comp), key=lambda g: g["order"]) for comp in uf.components()]


def _combine(gs: list[dict], ctx: Context) -> dict:
    rep = dict(gs[0])
    rep["members"] = tuple(sorted({m for g in gs for m in g["members"]}, key=ctx.raw_order.__getitem__))
    rep["member_norms"] = tuple(dict.fromkeys(n for g in gs for n in g["member_norms"]))
    if "member_types" in rep:
        by_member = {m: t for g in gs for m, t in zip(g["members"], g["member_types"])}
        rep["member_types"] = tuple(by_member[m] for m in rep["members"])
        types = set(rep["member_types"])
        rep["text_type"] = types.pop() if len(types) == 1 else "mixed"
    return rep


def pb_near_stage(pb_groups: pd.DataFrame, merges: list[tuple[str, str]], ctx: Context, note: str) -> pd.DataFrame:
    rows, n_merged, n_conflict = [], 0, 0
    for gs in _merge_components(pb_groups, merges):
        if len(gs) == 1:
            rows.append(gs[0])
            continue
        labels = sorted({g["label"] for g in gs})
        ids, texts = [g["group_id"] for g in gs], [g["text"] for g in gs]
        if len(labels) > 1:
            n_conflict += len(gs)
            for g in gs:
                ctx.excluded.add(g["group_id"], "phrasebank", "near_dedup", "label_conflict", g["text"], group_id=ids[0])
            ctx.group_report.append(_report_row("phrasebank", "near", texts, ids, "|".join(labels), "dropped_label_conflict"))
            continue
        for g in gs[1:]:
            n_merged += 1
            ctx.excluded.add(g["group_id"], "phrasebank", "near_dedup", "near_duplicate", g["text"], merged_into=ids[0], group_id=ids[0])
        ctx.group_report.append(_report_row("phrasebank", "near", texts, ids, labels[0], "merged"))
        rows.append(_combine(gs, ctx))
    out = pd.DataFrame(rows).sort_values("order", kind="stable").reset_index(drop=True)
    ctx.log.removed("near_dedup", "phrasebank", "near_duplicate", n_merged, "sentence", note)
    ctx.log.removed("near_dedup", "phrasebank", "label_conflict", n_conflict, "sentence", "merged group had conflicting labels; dropped")
    ctx.log.snapshot("near_dedup", "phrasebank", out, "sentence")
    return out


def fiqa_near_stage(fq_groups: pd.DataFrame, merges: list[tuple[str, str]], ctx: Context, note: str) -> pd.DataFrame:
    rows, n_merged = [], 0
    for gs in _merge_components(fq_groups, merges):
        if len(gs) == 1:
            rows.append(gs[0])
            continue
        ids, texts = [g["group_id"] for g in gs], [g["text"] for g in gs]
        for g in gs[1:]:
            n_merged += 1
            ctx.excluded.add(g["group_id"], "fiqa", "near_dedup", "near_duplicate", g["text"], merged_into=ids[0], group_id=ids[0])
        ctx.group_report.append(_report_row("fiqa", "near", texts, ids, "", "merged_annotations_pooled"))
        rows.append(_combine(gs, ctx))
    out = pd.DataFrame(rows).sort_values("order", kind="stable").reset_index(drop=True)
    ctx.log.removed("near_dedup", "fiqa", "near_duplicate", n_merged, "text", note)
    ctx.log.snapshot("near_dedup", "fiqa", out, "text")
    return out


# --------------------------------------------------------------------------- FiQA labels and overlap


def fiqa_label_stage(fq_groups: pd.DataFrame, ann_by_record: dict, ctx: Context) -> pd.DataFrame:
    rows, reasons, n_identical = [], Counter(), 0
    for g in fq_groups.to_dict("records"):
        anns = [a for rid in g["members"] for a in ann_by_record.get(rid, [])]
        res = label_group(anns, g["member_types"], ctx.label_cfg)
        if not res["ok"]:
            reasons[res["reason"]] += 1
            ctx.excluded.add(g["group_id"], "fiqa", "fiqa_labels", res["reason"], g["text"], group_id=g["group_id"])
            continue
        n_identical += res["n_raw_annotations"] - res["n_unique_annotations"]
        rows.append({
            **g, "label": res["label"], "text_type": res["text_type"],
            "n_raw_annotations": res["n_raw_annotations"], "n_unique_annotations": res["n_unique_annotations"],
            "n_targets": res["n_targets"], "targets": ";".join(res["targets"]),
            "scores": ";".join(f"{s:g}" for s in res["scores"]), "mean_score": round(res["mean_score"], 4),
            **{flag: res[flag] for flag in FLAG_COLUMNS},
        })
    for reason in ("no_annotation", "invalid_score", "text_type_conflict", "label_conflict"):
        ctx.log.removed("fiqa_labels", "fiqa", reason, reasons.get(reason, 0), "text")
    ctx.log.removed("fiqa_labels", "fiqa", "identical_annotations_merged", n_identical, "annotation", "same target and score within a kept text; not a text removal")
    out = pd.DataFrame(rows)
    ctx.log.snapshot("fiqa_labels", "fiqa", out, "text")
    return out


def cross_overlap_stage(fq: pd.DataFrame, pb_final: pd.DataFrame, merges: list[tuple[str, str]], ctx: Context) -> pd.DataFrame:
    """Remove FiQA texts that match any retained PhraseBank sentence (all splits)."""
    pb_norms = {n for norms in pb_final["member_norms"] for n in norms}
    pb_members = {m for ms in pb_final["members"] for m in ms}
    record_to_group = {m: gid for gid, ms in zip(fq["group_id"], fq["members"]) for m in ms}
    reason_by_group: dict[str, str] = {}
    for g in fq.to_dict("records"):
        if any(n in pb_norms for n in g["member_norms"]):
            reason_by_group[g["group_id"]] = "overlap_phrasebank_exact"
    for fiqa_id, pb_id in merges:
        gid = record_to_group.get(fiqa_id)
        if gid is not None and pb_id in pb_members and gid not in reason_by_group:
            reason_by_group[gid] = "overlap_phrasebank_near"
    text_by_group = dict(zip(fq["group_id"], fq["text"]))
    for gid, reason in reason_by_group.items():
        ctx.excluded.add(gid, "fiqa", "cross_dedup", reason, text_by_group[gid], group_id=gid)
    counts = Counter(reason_by_group.values())
    for reason in ("overlap_phrasebank_exact", "overlap_phrasebank_near"):
        ctx.log.removed("cross_dedup", "fiqa", reason, counts.get(reason, 0), "text")
    out = fq[~fq["group_id"].isin(reason_by_group)].reset_index(drop=True)
    ctx.log.snapshot("cross_dedup", "fiqa", out, "text")
    return out


# --------------------------------------------------------------------------- splits and manifest


def split_stage(pb_final: pd.DataFrame, ctx: Context) -> tuple[pd.DataFrame, list[str]]:
    sc = ctx.cfg["splits"]
    df = pb_final.rename(columns={"group_id": "sample_id"}).copy()
    df["split"] = make_splits(df, "sample_id", "label", sc["ratios"], int(sc["seed"]))
    train = df[df["split"] == "train"]
    subset_cols = []
    for f in sc.get("train_fractions") or []:
        col = fraction_column(float(f))
        subset = make_subset(train, "sample_id", "label", float(f), int(sc.get("subset_seed", sc["seed"])))
        df[col] = df["sample_id"].isin(subset)
        subset_cols.append(col)
    return df, subset_cols


def build_manifest(pb: pd.DataFrame, subset_cols: list[str], fq: pd.DataFrame) -> pd.DataFrame:
    pb_rows = pd.DataFrame({
        "sample_id": pb["sample_id"], "source": "phrasebank", "split": pb["split"],
        **{c: pb[c] for c in subset_cols},
        "text": pb["text"], "text_norm_hash": pb["norm"].map(text_hash), "label": pb["label"],
        "label_id": pb["label"].map(LABEL2ID), "text_type": "news", "merged_source_ids": pb["members"].map(";".join),
    })
    fq_rows = pd.DataFrame({
        "sample_id": fq["group_id"], "source": "fiqa", "split": "eval",
        "text": fq["text"], "text_norm_hash": fq["norm"].map(text_hash), "label": fq["label"],
        "label_id": fq["label"].map(LABEL2ID), "text_type": fq["text_type"], "merged_source_ids": fq["members"].map(";".join),
        **{c: fq[c] for c in ("n_raw_annotations", "n_unique_annotations", "n_targets", "targets", "scores", "mean_score", *FLAG_COLUMNS)},
    })
    columns = ["sample_id", "source", "split", *subset_cols, "text", "text_norm_hash", "label", "label_id", "text_type",
               "merged_source_ids", "n_raw_annotations", "n_unique_annotations", "n_targets", "targets", "scores",
               "mean_score", *FLAG_COLUMNS]
    pb_rows = pb_rows.sort_values("sample_id", kind="stable")
    return pd.concat([pb_rows, fq_rows], ignore_index=True).reindex(columns=columns)


# --------------------------------------------------------------------------- stages


def _prepare(cfg: dict) -> tuple[Context, pd.DataFrame, pd.DataFrame, dict, pd.DataFrame, dict[str, str]]:
    pb, records, anns, checksums = load_inputs(cfg)
    raw_order = {**dict(zip(pb["source_id"], pb["order"])), **dict(zip(records["record_id"], records["order"]))}
    ctx = Context(cfg, CleaningLog(), ExcludedLog(), [], _label_config(cfg), raw_order)
    pb_groups = pb_exact_stage(pb, ctx)
    fq_groups, ann_by_record = fiqa_exact_stage(records, anns, ctx)
    cands = build_candidates(pb_groups, fq_groups, ann_by_record, ctx)
    return ctx, pb_groups, fq_groups, ann_by_record, cands, checksums


def _scope_counts(cands: pd.DataFrame) -> dict[str, dict[str, int]]:
    out = {}
    for s in SCOPES:
        part = cands[cands["scope"] == s]
        out[s] = {"pairs": len(part), "numbers_differ": int(part["numbers_differ"].sum()), "negation_differs": int(part["negation_differs"].sum())}
    return out


def run_candidates(cfg: dict, review_dir: str | Path | None = None) -> dict[str, Any]:
    ctx, pb_groups, fq_groups, _, cands, _ = _prepare(cfg)
    rdir = resolve_path(review_dir or cfg["outputs"]["review_dir"])
    stats = sync_review_file(cands, rdir)
    write_csv(pd.DataFrame(ctx.group_report), rdir / EXACT_GROUPS_FILE)
    log = ctx.log.to_frame()
    review = read_csv(rdir / REVIEW_FILE, text=True)
    decided = review["decision"].str.strip().str.lower().isin(DECISIONS)
    per_scope = _scope_counts(cands)
    for s in SCOPES:
        per_scope[s]["decided"] = int(decided[review["scope"] == s].sum())
    summary = {"log": log, "per_scope": per_scope, **stats, "threshold": cfg["dedup"]["similarity_threshold"]}
    write_text(_review_markdown(summary), rdir / SUMMARY_FILE)
    return summary


def run_finalize(cfg: dict, mode: str | None = None, out_dir: str | Path | None = None,
                 review_dir: str | Path | None = None, force: bool = False) -> dict[str, Any]:
    mode = mode or cfg["dedup"]["near_dup_mode"]
    if mode not in ("exact_only", "review"):
        raise ValueError(f"unknown near_dup_mode {mode!r}")
    ctx, pb_groups, fq_groups, ann_by_record, cands, checksums = _prepare(cfg)
    rdir = resolve_path(review_dir or cfg["outputs"]["review_dir"])
    if mode == "review":
        merges = read_decisions(rdir, cands)
        note = "merge decisions from near_dup_review.csv"
    else:
        merges = {s: [] for s in SCOPES}
        counts = _scope_counts(cands)
        note = "exact_only mode: candidates listed, not applied ({})".format(", ".join(f"{s}={c['pairs']}" for s, c in counts.items()))

    pb_final = pb_near_stage(pb_groups, merges["pb_internal"], ctx, note)
    fq_merged = fiqa_near_stage(fq_groups, merges["fiqa_internal"], ctx, note)
    fq_labeled = fiqa_label_stage(fq_merged, ann_by_record, ctx)
    fq_final = cross_overlap_stage(fq_labeled, pb_final, merges["fiqa_vs_pb"], ctx)
    pb_split, subset_cols = split_stage(pb_final, ctx)
    manifest = build_manifest(pb_split, subset_cols, fq_final)
    for s in ("train", "val", "test"):
        ctx.log.snapshot(f"final_{s}", "phrasebank", manifest[(manifest["source"] == "phrasebank") & (manifest["split"] == s)], "sentence")
    ctx.log.snapshot("final_eval", "fiqa", manifest[manifest["source"] == "fiqa"], "text")

    odir = resolve_path(out_dir or cfg["outputs"]["processed_dir"])
    fractions = [float(f) for f in cfg["splits"].get("train_fractions") or []]
    hashes = split_hashes(manifest, fractions)
    data_version = stable_hash(hashes)
    hashes_path = odir / "split_hashes.json"
    if hashes_path.exists() and not force:
        old = read_json(hashes_path)
        if old.get("hashes") != hashes:
            raise FrozenSplitsError(
                f"{hashes_path} already holds different splits (data_version {old.get('data_version')} -> {data_version}). "
                "Runs trained on the old splits would no longer match. Re-run with --force only if you intend to retrain."
            )
    write_csv(manifest, odir / "data_manifest.csv")
    write_csv(ctx.log.to_frame(), odir / "cleaning_log.csv")
    write_csv(ctx.excluded.to_frame(), odir / "excluded.csv")
    write_csv(split_stats(manifest, subset_cols), odir / "split_stats.csv")
    write_csv(pd.DataFrame(ctx.group_report), odir / "duplicate_groups.csv")
    write_json({"data_version": data_version, "hashes": hashes}, hashes_path)
    write_json({
        "stage": "finalize", "created_utc": now_utc(), "near_dup_mode": mode,
        "similarity_threshold": cfg["dedup"]["similarity_threshold"], "near_dup_candidates": _scope_counts(cands),
        "raw_sha256": checksums, "data_config_hash": stable_hash(cfg), "data_version": data_version,
        "n_rows": {"phrasebank": int((manifest["source"] == "phrasebank").sum()), "fiqa": int((manifest["source"] == "fiqa").sum())},
        "environment": environment_snapshot(PROJECT_ROOT),
    }, odir / "prepare_meta.json")
    return {"mode": mode, "out_dir": odir, "data_version": data_version, "manifest": manifest, "log": ctx.log.to_frame()}


# --------------------------------------------------------------------------- review summary


def _review_markdown(s: dict[str, Any]) -> str:
    log: pd.DataFrame = s["log"]

    def val(step: str, dataset: str, reason: str = "", kind: str = "removed", col: str = "n_removed") -> int:
        hit = log[(log["step"] == step) & (log["dataset"] == dataset) & (log["kind"] == kind) & (log["reason"].fillna("") == reason)]
        return int(hit[col].iloc[0]) if len(hit) else 0

    lines = [
        "# Near-duplicate review",
        "",
        f"Generated {now_utc()}. Candidates: normalized Levenshtein similarity >= {s['threshold']} "
        "(1 - distance / max length, on NFKC + casefold + whitespace-collapsed text), exact matches excluded.",
        "",
        "## Automatic steps (no review needed)",
        "",
        "| dataset | raw items | exact duplicates merged | dropped: label conflict | after exact dedup |",
        "|---|---|---|---|---|",
        f"| PhraseBank (sentences) | {val('load', 'phrasebank', kind='snapshot', col='n_remaining')} | "
        f"{val('exact_dedup', 'phrasebank', 'exact_duplicate')} | {val('exact_dedup', 'phrasebank', 'label_conflict')} | "
        f"{val('exact_dedup', 'phrasebank', kind='snapshot', col='n_remaining')} |",
        f"| FiQA (records -> texts) | {val('load', 'fiqa', kind='snapshot', col='n_remaining')} | "
        f"{val('exact_dedup', 'fiqa', 'exact_duplicate_text')} | (decided after pooling, at finalize) | "
        f"{val('exact_dedup', 'fiqa', kind='snapshot', col='n_remaining')} |",
        "",
        f"Every merged or dropped exact group is listed in `{EXACT_GROUPS_FILE}`.",
        "",
        f"## Pairs to review: `{REVIEW_FILE}` ({s['n_pairs']} pairs, {s['n_decided']} decided)",
        "",
        "| scope | pairs | numbers differ | negation differs | decided |",
        "|---|---|---|---|---|",
    ]
    for scope, c in s["per_scope"].items():
        lines.append(f"| {scope} | {c['pairs']} | {c['numbers_differ']} | {c['negation_differs']} | {c['decided']} |")
    if s["n_stale"]:
        lines += ["", f"{s['n_stale']} previously listed pairs are no longer candidates; they were moved to `{STALE_FILE}`."]
    lines += [
        "",
        "## How to review",
        "",
        "For every row, fill `decision` with `merge` or `keep`:",
        "",
        "- `merge`: the same text; wording differs only in formatting, punctuation or trivial edits.",
        "- `keep`: the meaning differs, e.g. a different number, entity, or a negation (`numbers_differ` / "
        "`negation_differs` / `only_in_a` / `only_in_b` are hints only).",
        "",
        "Put a short reason in `reason` (numbers / entity / negation / formatting / other) and your initials in `reviewer`.",
        "",
        "What a `merge` does:",
        "",
        "- `pb_internal`: the two sentences become one (lowest source ID kept). If their labels differ, the merged group is dropped. "
        "These decisions change the splits, so settle them before the splits are frozen.",
        "- `fiqa_internal`: the texts pool their annotations before labeling.",
        "- `fiqa_vs_pb`: the FiQA text is removed from the evaluation set (leakage).",
        "",
        "If you edit the file in Excel, save it as \"CSV UTF-8\". Then run:",
        "",
        "    python scripts/prepare_data.py --stage finalize --mode review",
        "",
        "To freeze the data without near-duplicate merging instead:",
        "",
        "    python scripts/prepare_data.py --stage finalize --mode exact_only",
        "",
    ]
    return "\n".join(lines)
