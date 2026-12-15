"""A4 manual error analysis: check the two submitted annotation sheets, measure agreement, and
build the adjudication sheet and the final error table.

Inputs (never modified):
  reports/round2/errors/annotation/annotation_items.csv     frozen items shown to annotators
  reports/round2/errors/annotation/annotation_key.csv       item -> model sample(s)
  reports/round2/errors/annotation/submitted/annotator_A.xlsx, annotator_B.xlsx
                                                            the sheets exactly as submitted

Usage:
  python scripts/a4_analyze.py public
      Recomputes the agreement and error counts from data/annotations/a4_labels.csv.
      This public file contains IDs, sample membership, and labels without text or notes.

  python scripts/a4_analyze.py check
      Checks both sheets against the guideline rules that can be checked mechanically, computes
      Cohen's kappa on the labels as submitted (before any adjudication), and writes
        a4_agreement.md       kappa, checks, disagreements
        a4_adjudication.xlsx  rows to resolve by discussion; column "final" is left blank
      It refuses to overwrite an a4_adjudication.xlsx that already has a final label filled in.

  python scripts/a4_analyze.py table
      Reads the filled a4_adjudication.xlsx and writes
        a4_final_labels.csv   one final cause per item
        a4_error_table.csv    counts per cause and model-by-dataset sample (each column sums to 50)
        a4_error_table.tex    the same counts as rows for the report's Table tab:errors

Kappa is computed only on the submitted labels; adjudication does not change it.
"""

import csv
import random
import sys
from collections import Counter
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "reports" / "round2" / "errors" / "annotation"
SUB = ANN / "submitted"
ORDER = ["GOLD", "TARGET", "MIXED", "OVERREAD", "TRADING", "FIGURES", "EXPLICIT", "EVENT", "OTHER"]
POLAR_ONLY = {"TRADING", "FIGURES", "EXPLICIT", "EVENT"}
COLUMNS = [("PhraseBank", "bert"), ("PhraseBank", "finbert"), ("FiQA", "bert"), ("FiQA", "finbert")]
SAMPLE_SIZE = 50
BOOT = 5000

# The guideline clause that decides between two codes, keyed by the earlier code of the pair.
HINT = {
    "GOLD": "GOLD only if you would give a different label AND most finance readers would agree; "
            "not if you can see why gold is right.",
    "TARGET": "TARGET only if the text names several companies/assets, the target is not the main subject, "
              "and the label would differ for the main subject or the overall tone.",
    "MIXED": "MIXED only if the text has BOTH a positive and a negative signal about the same subject and the "
             "model went with the other side; if only one side is present, the later code applies.",
    "OVERREAD": "OVERREAD if gold is neutral and the prediction follows a word that sounds polar on its own; "
                "OTHER only if nothing fits, even loosely.",
    "TRADING": "TRADING if trading language (positions, chart/indicator talk, slang, sarcasm, emoji) carries the "
               "sentiment; a plain price move is FIGURES, a business event without trading language is EVENT.",
    "FIGURES": "FIGURES if the label depends on a financial figure going up or down or being good or bad, "
               "including evaluative words that describe a figure.",
    "EXPLICIT": "EXPLICIT if an everyday evaluative word (not about a figure) carries the sentiment; "
                "otherwise EVENT.",
    "EVENT": "EVENT if the polarity comes from what a business event means for the company.",
}


def norm(x):
    return "" if x is None else str(x).strip()


def load_items():
    with open(ANN / "annotation_items.csv", encoding="utf-8") as f:
        items = {r["item_id"]: r for r in csv.DictReader(f)}
    with open(ANN / "annotation_key.csv", encoding="utf-8") as f:
        key = {r["item_id"]: r for r in csv.DictReader(f)}
    return items, key


def load_sheet(path):
    ws = openpyxl.load_workbook(path, read_only=True)["Labels"]
    rows = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r and r[0] is not None:
            rows[norm(r[0])] = r
    return rows


def check_sheet(rows, items):
    """Return a list of (item, problem) for the rules that can be checked mechanically."""
    hard, alt_flags = [], []
    if set(rows) != set(items):
        hard.append(("ALL", f"item set differs: missing {sorted(set(items) - set(rows))}, "
                            f"extra {sorted(set(rows) - set(items))}"))
    for iid, it in items.items():
        r = rows.get(iid)
        if r is None:
            continue
        _, ds, tt, text, tgt, sc, gold, pred, cat, note = r[:10]
        for name, a, b in [("dataset", ds, it["dataset"]), ("text type", tt, it["text_type"]),
                           ("text", text, it["text"]), ("target", tgt, it["fiqa_target"]),
                           ("gold", gold, it["gold"]), ("prediction", pred, it["prediction"])]:
            if norm(a) != norm(b):
                hard.append((iid, f"{name} differs from the frozen item"))
        if it["fiqa_score"] and (sc is None or abs(float(sc) - float(it["fiqa_score"])) > 1e-9):
            hard.append((iid, "FiQA score differs from the frozen item"))
        cat, note, g = norm(cat).upper(), norm(note), it["gold"]
        if cat not in ORDER:
            hard.append((iid, f"missing or invalid category {cat!r}"))
            continue
        if cat == "TARGET" and it["dataset"] != "FiQA":
            hard.append((iid, "TARGET on a PhraseBank item"))
        if g == "neutral" and cat in POLAR_ONLY:
            hard.append((iid, f"{cat} with gold neutral (step 4 allows only OVERREAD or OTHER)"))
        if g != "neutral" and cat == "OVERREAD":
            hard.append((iid, f"OVERREAD with gold {g}"))
        if cat == "GOLD":
            labels = [w for w in ("positive", "negative", "neutral") if w in note.lower()]
            if not labels:
                hard.append((iid, "GOLD without a proposed label in the note"))
            elif labels == [g]:
                hard.append((iid, "GOLD note proposes the gold label itself"))
        if cat == "OTHER" and not note:
            hard.append((iid, "OTHER without a reason in the note"))
        low = note.upper()
        for code in ORDER:
            if f"ALT: {code}" in low or f"ALT:{code}" in low:
                if ORDER.index(code) < ORDER.index(cat):
                    alt_flags.append((iid, cat, code))
    return hard, alt_flags


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return (po - pe) / (1 - pe), po


def kappa_ci(a, b, seed=0):
    rng = random.Random(seed)
    n, ks = len(a), []
    for _ in range(BOOT):
        s = [rng.randrange(n) for _ in range(n)]
        ks.append(kappa([a[j] for j in s], [b[j] for j in s])[0])
    ks.sort()
    return ks[int(0.025 * BOOT)], ks[int(0.975 * BOOT) - 1]


def landis_koch(k):
    for lo, word in [(0.81, "almost perfect"), (0.61, "substantial"), (0.41, "moderate"),
                     (0.21, "fair"), (0.0, "slight")]:
        if k >= lo:
            return word
    return "poor"


def members(key, dataset, model):
    col = f"in_{model}_sample"
    return [i for i, r in key.items() if r["dataset"] == dataset and r[col] == "True"]


def cmd_check():
    items, key = load_items()
    sheets = {f: load_sheet(SUB / f"annotator_{f}.xlsx") for f in "AB"}
    ids = sorted(items)
    lab = {f: {i: norm(sheets[f][i][8]).upper() for i in ids} for f in "AB"}
    note = {f: {i: norm(sheets[f][i][9]) for i in ids} for f in "AB"}

    lines = ["# A4 annotation: checks and agreement", "",
             "Written by `scripts/a4_analyze.py check` from `submitted/annotator_A.xlsx` and "
             "`submitted/annotator_B.xlsx` (unchanged copies of the sheets as submitted).", ""]
    all_hard, flags = {}, {}
    for f in "AB":
        hard, alt = check_sheet(sheets[f], items)
        all_hard[f], flags[f] = hard, alt
    lines += ["## Guideline checks", ""]
    for f in "AB":
        lines.append(f"- Annotator {f}: {len(sheets[f])} rows; rule violations: {len(all_hard[f])}"
                     + "".join(f"\n  - {i}: {p}" for i, p in all_hard[f]))
    lines += ["", "Checked: all items present; item columns identical to the frozen items; valid category; "
              "TARGET only on FiQA; OVERREAD only with gold neutral; TRADING/FIGURES/EXPLICIT/EVENT only with "
              "gold positive or negative; GOLD note gives a label different from gold; OTHER has a reason.", "",
              "Notes that name an earlier code as `alt:` (the guidelines ask for the later one). "
              "`alt: GOLD` matches the GOLD rule (gold defensible, annotator leaning the other way) and needs "
              "no action; the others are listed for adjudication.", ""]
    for f in "AB":
        for i, cat, code in flags[f]:
            lines.append(f"- {f} {i}: chose {cat}, alt {code}")
    if any(all_hard.values()):
        lines += ["", "**Rule violations found: fix them in the sheets before computing agreement.**"]

    a, b = [lab["A"][i] for i in ids], [lab["B"][i] for i in ids]
    k, po = kappa(a, b)
    lo, hi = kappa_ci(a, b)
    lines += ["", "## Agreement before adjudication", "",
              f"- Items: {len(ids)}; identical labels: {sum(x == y for x, y in zip(a, b))} ({po:.1%})",
              f"- Cohen's kappa: {k:.3f}, 95% bootstrap CI [{lo:.3f}, {hi:.3f}] ({BOOT} item resamples, seed 0); "
              f"{landis_koch(k)} on the Landis-Koch scale"]
    for ds in ("PhraseBank", "FiQA"):
        sub = [j for j, i in enumerate(ids) if items[i]["dataset"] == ds]
        kd, pd_ = kappa([a[j] for j in sub], [b[j] for j in sub])
        lines.append(f"- {ds}: {len(sub)} items, kappa {kd:.3f}, agreement {pd_:.1%}")
    lines += ["", "Label counts:", ""]
    for f in "AB":
        c = Counter(lab[f].values())
        lines.append(f"- {f}: " + ", ".join(f"{code} {c[code]}" for code in ORDER))
    pairs = Counter(tuple(sorted((x, y), key=ORDER.index)) for x, y in zip(a, b) if x != y)
    lines += ["", "Disagreement pairs (earlier code first): "
              + ", ".join(f"{p[0]}/{p[1]} {n}" for p, n in pairs.most_common())]

    # adjudication rows: disagreements, plus agreed rows whose note names an earlier non-GOLD code
    agreed_flag = sorted({i for f in "AB" for i, cat, code in flags[f]
                          if code != "GOLD" and lab["A"][i] == lab["B"][i]})
    todo = [i for i in ids if lab["A"][i] != lab["B"][i]] + agreed_flag
    out = ANN / "a4_adjudication.xlsx"
    if out.exists():
        old = openpyxl.load_workbook(out)["Adjudication"]
        if any(norm(r[12]) for r in old.iter_rows(min_row=2, values_only=True)
               if r and r[0] and norm(r[1]) == "disagreement"):
            sys.exit(f"{out} already has final labels; not overwriting it.")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Adjudication"
    head = ["item", "type", "dataset", "text type", "text", "FiQA target", "FiQA score", "gold", "prediction",
            "A label / note", "B label / note", "guideline point that decides", "final", "resolution note"]
    ws.append(head)
    for i in todo:
        it = items[i]
        kind = "disagreement" if lab["A"][i] != lab["B"][i] else "agreed, check alt"
        codes = {lab["A"][i], lab["B"][i]} | {c for f in "AB" for j, _, c in flags[f] if j == i}
        first = min(codes, key=ORDER.index)
        ws.append([i, kind, it["dataset"], it["text_type"], it["text"], it["fiqa_target"],
                   float(it["fiqa_score"]) if it["fiqa_score"] else None, it["gold"], it["prediction"],
                   f"{lab['A'][i]}" + (f" ({note['A'][i]})" if note["A"][i] else ""),
                   f"{lab['B'][i]}" + (f" ({note['B'][i]})" if note["B"][i] else ""),
                   HINT.get(first, ""),
                   lab["A"][i] if kind != "disagreement" else None, None])
    dv = DataValidation(type="list", formula1='"' + ",".join(ORDER) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"M2:M{len(todo) + 1}")
    widths = [7, 16, 11, 9, 60, 12, 9, 9, 10, 28, 28, 50, 12, 30]
    for col, w in zip("ABCDEFGHIJKLMN", widths):
        ws.column_dimensions[col].width = w
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="E8F0FE")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        row[12].fill = PatternFill("solid", fgColor="FFF3E0")
    ws.freeze_panes = "B2"
    info = wb.create_sheet("How to adjudicate")
    for line in [
        "Resolve each row together, by discussion, using the frozen guidelines (Guidelines tab of your sheets).",
        "Disagreement rows: pick the final category in column 'final' (dropdown).",
        "'agreed, check alt' rows: both of you chose the same category, but a note names an earlier category.",
        "  The first-match rule says the earlier category wins if it applies. Keep the pre-filled label if it",
        "  does not apply; change it if it does.",
        "Write a short reason in 'resolution note' when you change a label or the call was close.",
        "Do not edit the submitted sheets. Kappa is computed from them and stays as it is.",
        "When done, save this file in place and run: python scripts/a4_analyze.py table",
    ]:
        info.append([line])
    info.column_dimensions["A"].width = 110
    wb.save(out)

    lines += ["", f"## Adjudication", "",
              f"`a4_adjudication.xlsx`: {len(todo)} rows ({len(todo) - len(agreed_flag)} disagreements, "
              f"{len(agreed_flag)} agreed rows with an earlier `alt:` code: {', '.join(agreed_flag)}).", ""]
    (ANN / "a4_agreement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_table():
    items, key = load_items()
    sheets = {f: load_sheet(SUB / f"annotator_{f}.xlsx") for f in "AB"}
    ids = sorted(items)
    lab = {f: {i: norm(sheets[f][i][8]).upper() for i in ids} for f in "AB"}
    ws = openpyxl.load_workbook(ANN / "a4_adjudication.xlsx")["Adjudication"]
    adj = {norm(r[0]): (norm(r[1]), norm(r[12]).upper(), norm(r[13]))
           for r in ws.iter_rows(min_row=2, values_only=True) if r and r[0]}
    final, missing = {}, []
    for i in ids:
        if i in adj:
            kind, lab_final, _ = adj[i]
            if lab_final not in ORDER:
                missing.append(i)
                continue
            final[i] = lab_final
        elif lab["A"][i] == lab["B"][i]:
            final[i] = lab["A"][i]
        else:
            missing.append(i)
    if missing:
        sys.exit(f"No valid final label for: {', '.join(missing)}")
    # same rules as for the annotators
    for i, c in final.items():
        g = items[i]["gold"]
        assert not (c == "TARGET" and items[i]["dataset"] != "FiQA"), i
        assert not (g == "neutral" and c in POLAR_ONLY), i
        assert not (g != "neutral" and c == "OVERREAD"), i
    with open(ANN / "a4_final_labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "dataset", "gold", "prediction", "label_A", "label_B", "final", "adjudicated",
                    "resolution_note"])
        for i in ids:
            w.writerow([i, items[i]["dataset"], items[i]["gold"], items[i]["prediction"], lab["A"][i],
                        lab["B"][i], final[i], i in adj, adj.get(i, ("", "", ""))[2]])
    counts = {}
    for ds, m in COLUMNS:
        mem = members(key, ds, m)
        assert len(mem) == SAMPLE_SIZE, (ds, m, len(mem))
        counts[(ds, m)] = Counter(final[i] for i in mem)
    with open(ANN / "a4_error_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cause"] + [f"{ds}_{m}" for ds, m in COLUMNS])
        for code in ORDER:
            w.writerow([code] + [counts[c][code] for c in COLUMNS])
        w.writerow(["total"] + [sum(counts[c].values()) for c in COLUMNS])
    tex = []
    for code in ORDER:
        cells = []
        for ds, m in COLUMNS:
            cells.append("--" if code == "TARGET" and ds == "PhraseBank" else str(counts[(ds, m)][code]))
        tex.append(f"{code} & " + " & ".join(cells) + r" \\")
    (ANN / "a4_error_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("cause      " + "  ".join(f"{ds[:2]}-{m:8s}" for ds, m in COLUMNS))
    for code in ORDER:
        print(f"{code:10s} " + "  ".join(f"{counts[c][code]:11d}" for c in COLUMNS))
    print(f"changed at adjudication: {sum(1 for i in adj if final[i] not in (lab['A'][i], lab['B'][i]))} "
          f"rows outside both annotators' labels")


def cmd_public():
    path = ROOT / "data" / "annotations" / "a4_labels.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: row["item_id"])
    key = {row["item_id"]: row for row in rows}
    if len(rows) != len(key):
        raise SystemExit(f"Duplicate item IDs in {path}")
    if any(row[label] not in ORDER for row in rows for label in ("label_A", "label_B", "final")):
        raise SystemExit(f"Unexpected error category in {path}")

    a = [row["label_A"] for row in rows]
    b = [row["label_B"] for row in rows]
    value, agreement = kappa(a, b)
    lo, hi = kappa_ci(a, b)
    print(f"Items: {len(rows)}; identical labels: {sum(x == y for x, y in zip(a, b))} ({agreement:.1%})")
    print(f"Cohen's kappa: {value:.3f}, 95% bootstrap CI [{lo:.3f}, {hi:.3f}]")
    for dataset in ("PhraseBank", "FiQA"):
        subset = [row for row in rows if row["dataset"] == dataset]
        value, agreement = kappa([row["label_A"] for row in subset], [row["label_B"] for row in subset])
        print(f"{dataset}: {len(subset)} items, kappa {value:.3f}, agreement {agreement:.1%}")

    counts = {}
    for dataset, model in COLUMNS:
        item_ids = members(key, dataset, model)
        if len(item_ids) != SAMPLE_SIZE:
            raise SystemExit(f"Expected {SAMPLE_SIZE} items for {dataset} / {model}, got {len(item_ids)}")
        counts[dataset, model] = Counter(key[item_id]["final"] for item_id in item_ids)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["cause", *(f"{dataset}_{model}" for dataset, model in COLUMNS)])
    for code in ORDER:
        writer.writerow([code, *(counts[column][code] for column in COLUMNS)])
    writer.writerow(["total", *(sum(counts[column].values()) for column in COLUMNS)])


if __name__ == "__main__":
    {"check": cmd_check, "table": cmd_table, "public": cmd_public}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
