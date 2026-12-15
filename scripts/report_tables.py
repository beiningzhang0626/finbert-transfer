"""LaTeX tables and number macros for the report draft (paper/generated/), read from outputs/ only.

  python scripts/report_tables.py

Every number in paper/report.tex that comes from a result is either in one of these tables or a macro from
numbers.tex, so rerunning this script after a rerun of the pipeline updates the draft.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R1, R2 = ROOT / "outputs", ROOT / "outputs" / "round2"
OUT = ROOT / "paper" / "generated"
STRAT = {"head_only": "Linear head", "head_only_mlp": "MLP head", "lora": "LoRA"}
FRAC = {1.0: "100\\%", 0.5: "50\\%", 0.25: "25\\%", 0.1: "10\\%", 0.05: "5\\%"}


def f3(x: float) -> str:
    """0.7404 -> .740 ; keeps the minus sign typographic."""
    s = f"{x:.3f}".replace("0.", ".", 1)
    return s.replace("-", "$-$")


def sg(x: float) -> str:
    """Signed gap: +.041 / -.006."""
    s = f"{x:+.3f}".replace("0.", ".", 1)
    return s.replace("-", "$-$")


def ci(lo: float, hi: float) -> str:
    return f"[{sg(lo)}, {sg(hi)}]"


def macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def load_summary(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def cell(s: pd.DataFrame, ev: str, sub: str, strat: str, frac: float) -> pd.Series | None:
    d = s[(s.eval_set == ev) & (s.subgroup == sub) & (s.strategy == strat) & (abs(s.fraction - frac) < 1e-9)]
    return None if d.empty else d.iloc[0]


def main_table(s2: pd.DataFrame) -> str:
    """Round 2, 100% and 25%, every strategy: macro-F1 per model and the paired gap."""
    lines = [r"\begin{tabular}{@{}llccrccrrr@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{PhraseBank test} & \multicolumn{3}{c}{FiQA primary} & \multicolumn{2}{c}{FiQA $\Delta$} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-10}",
             r"Strategy & Data & BERT & FinBERT & $\Delta$ & BERT & FinBERT & $\Delta$ & Headl. & Posts \\", r"\midrule"]
    strategies = [k for k in STRAT if k in set(s2.strategy)]
    for i, k in enumerate(strategies):
        for frac in (1.0, 0.25):
            pb, fq = cell(s2, "pb_test", "all", k, frac), cell(s2, "fiqa", "primary", k, frac)
            hd, po = cell(s2, "fiqa", "primary_headline", k, frac), cell(s2, "fiqa", "primary_post", k, frac)
            name = STRAT[k] if frac == 1.0 else ""
            lines.append(f"{name} & {FRAC[frac]} & {f3(pb.baseline_f1_mean)} & {f3(pb.treatment_f1_mean)} & {sg(pb.gap_mean)} & "
                         f"{f3(fq.baseline_f1_mean)} & {f3(fq.treatment_f1_mean)} & {sg(fq.gap_mean)} & {sg(hd.gap_mean)} & {sg(po.gap_mean)} \\\\")
        if i < len(strategies) - 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def full_table(s2: pd.DataFrame) -> str:
    """Appendix: every strategy and fraction, gaps with two-level 95% CIs."""
    lines = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"Strategy & Data & PhraseBank test & FiQA primary & FiQA headlines & FiQA posts \\", r"\midrule"]
    strategies = [k for k in STRAT if k in set(s2.strategy)]
    for i, k in enumerate(strategies):
        for frac in (1.0, 0.5, 0.25, 0.1, 0.05):
            cells = []
            for ev, sub in [("pb_test", "all"), ("fiqa", "primary"), ("fiqa", "primary_headline"), ("fiqa", "primary_post")]:
                c = cell(s2, ev, sub, k, frac)
                cells.append(f"{sg(c.gap_mean)} {{\\scriptsize {ci(c.gap_ci_low, c.gap_ci_high)}}}")
            lines.append(f"{STRAT[k] if frac == 1.0 else ''} & {FRAC[frac]} & " + " & ".join(cells) + r" \\")
        if i < len(strategies) - 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def scores_table(s2: pd.DataFrame) -> str:
    """Appendix: macro-F1 per model, mean (SD over seeds), all strategies and fractions."""
    lines = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{PhraseBank test} & \multicolumn{2}{c}{FiQA headlines} & \multicolumn{2}{c}{FiQA posts} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
             r"Strategy & Data & BERT & FinBERT & BERT & FinBERT & BERT & FinBERT \\", r"\midrule"]
    strategies = [k for k in STRAT if k in set(s2.strategy)]
    for i, k in enumerate(strategies):
        for frac in (1.0, 0.5, 0.25, 0.1, 0.05):
            cells = []
            for ev, sub in [("pb_test", "all"), ("fiqa", "primary_headline"), ("fiqa", "primary_post")]:
                c = cell(s2, ev, sub, k, frac)
                cells += [f"{f3(c.baseline_f1_mean)} {{\\scriptsize({f3(c.baseline_f1_sd)})}}",
                          f"{f3(c.treatment_f1_mean)} {{\\scriptsize({f3(c.treatment_f1_sd)})}}"]
            lines.append(f"{STRAT[k] if frac == 1.0 else ''} & {FRAC[frac]} & " + " & ".join(cells) + r" \\")
        if i < len(strategies) - 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def verdict(row: pd.Series) -> str:
    if pd.isna(row.estimate):
        return "--"
    if bool(row.supported):
        return r"\textbf{yes}"
    return "no" + ("$^{\\ast}$" if not bool(row.direction_as_expected) and bool(row.ci_excludes_zero) else "")


def hyp_table(h1: pd.DataFrame, h2: pd.DataFrame) -> str:
    """Round 1 (5 seeds, example bootstrap, pre-registered tests) next to round 2 (10 seeds, two-level rule)."""
    spec = [("H1", "H1", "H1", r"$\Delta_{\text{PB}} > 0$"),
            ("H2", "H2", "H2", r"$\Delta_{\text{post}} - \Delta_{\text{headl.}} < 0$"),
            ("H3 (PB)", "H3_pb", "H3_pb", r"larger $\Delta$ with less data"),
            ("H3 (FiQA)", "H3_fiqa", "H3_fiqa", r"same, FiQA primary"),
            ("H4 (100\\%)", "H4_f100", "H4_f100", r"$\Delta_{\text{LoRA}} - \Delta_{\text{head}} \neq 0$"),
            ("H4 (25\\%)", "H4_f025", "H4_f025", r"$\Delta_{\text{LoRA}} - \Delta_{\text{head}} \neq 0$")]
    lines = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Round 1 (5 seeds)} & \multicolumn{2}{c}{Round 2 (10 seeds)} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Test & Prediction & Estimate [95\% CI] & Supp. & Estimate [95\% CI] & Supp. \\", r"\midrule"]
    for label, id1, id2, pred in spec:
        a = h1[h1.id == id1].iloc[0]
        b = h2[h2.id == id2].iloc[0]
        ra = f"{sg(a.estimate)} {ci(a.ci_low, a.ci_high)}"
        rb = "not run" if pd.isna(b.estimate) else f"{sg(b.estimate)} {ci(b.ci_low, b.ci_high)}"
        lines.append(f"{label} & {pred} & {ra} & {verdict(a)} & {rb} & {verdict(b)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def diagnostics_table() -> str:
    """H1 and H2 under the declared secondary views (round 2, linear head, 100%)."""
    views = [("Main view (3-class macro-F1)", R2 / "hypotheses.csv", ("H1", "H2")),
             ("All-annotator-agreement test subset (A5)", R2 / "secondary" / "allagree_hypotheses.csv", ("H1",)),
             ("Neutral band 0.05 (A3)", R2 / "secondary" / "band005_hypotheses.csv", ("H2",)),
             ("Neutral band 0.20 (A3)", R2 / "secondary" / "band020_hypotheses.csv", ("H2",)),
             ("Polarity view, 2-class (exploratory)", R2 / "polarity_hypotheses.csv", ("H1", "H2")),
             ("Spearman correlation (A2)", R2 / "secondary" / "spearman_hypotheses.csv", ("H2",)),
             ("Prior correction, gold shares (A1, upper bound)", R2 / "secondary" / "prior_oracle_hypotheses.csv", ("H2",)),
             ("Prior correction, EM shares (A1)$^\\dagger$", R2 / "secondary" / "prior_em_hypotheses.csv", ("H2",))]
    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r"View & H1: $\Delta_{\text{PB}}$ & H2: $\Delta_{\text{post}} - \Delta_{\text{headl.}}$ \\", r"\midrule"]
    for name, path, ids in views:
        h = pd.read_csv(path).set_index("id")
        cells = []
        for hid in ("H1", "H2"):
            r = h.loc[hid] if hid in ids and hid in h.index else None
            cells.append("--" if r is None or pd.isna(r.estimate) else f"{sg(r.estimate)} {ci(r.ci_low, r.ci_high)}")
        lines.append(f"{name} & {cells[0]} & {cells[1]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def probe_table() -> str:
    p = pd.read_csv(R2 / "secondary" / "probe_check.csv")
    g = p.groupby(["model", "fraction"])[["probe_val_macro_f1", "head_val_macro_f1", "probe_test_macro_f1"]].mean()
    lines = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{BERT} & \multicolumn{3}{c}{FinBERT} & Probe $\Delta$ \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Data & Probe val & Head val & Probe test & Probe val & Head val & Probe test & PB test \\", r"\midrule"]
    for frac in (1.0, 0.5, 0.25, 0.1, 0.05):
        b, f = g.loc[("bert", frac)], g.loc[("finbert", frac)]
        lines.append(f"{FRAC[frac]} & {f3(b.probe_val_macro_f1)} & {f3(b.head_val_macro_f1)} & {f3(b.probe_test_macro_f1)} & "
                     f"{f3(f.probe_val_macro_f1)} & {f3(f.head_val_macro_f1)} & {f3(f.probe_test_macro_f1)} & "
                     f"{sg(f.probe_test_macro_f1 - b.probe_test_macro_f1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def spearman_table() -> str:
    """Rank correlation of p(pos) - p(neg) with the FiQA score: FinBERT - BERT gap per strategy, fraction, text type."""
    sp = pd.read_csv(R2 / "secondary" / "spearman_summary.csv")
    lines = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{FiQA headlines} & \multicolumn{2}{c}{FiQA posts} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Strategy & Data & $\rho$ BERT / FinBERT & $\Delta\rho$ [95\% CI] & $\rho$ BERT / FinBERT & $\Delta\rho$ [95\% CI] \\", r"\midrule"]
    strategies = [k for k in STRAT if k in set(sp.strategy)]
    for i, k in enumerate(strategies):
        for frac in (1.0, 0.5, 0.25, 0.1, 0.05):
            cells = []
            for sub in ("primary_headline", "primary_post"):
                r = sp[(sp.strategy == k) & (abs(sp.fraction - frac) < 1e-9) & (sp.subgroup == sub)].iloc[0]
                cells += [f"{f3(r.baseline_rho_mean)} / {f3(r.treatment_rho_mean)}", f"{sg(r.gap_mean)} {ci(r.gap_ci_low, r.gap_ci_high)}"]
            lines.append(f"{STRAT[k] if frac == 1.0 else ''} & {FRAC[frac]} & " + " & ".join(cells) + r" \\")
        if i < len(strategies) - 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def numbers(s2: pd.DataFrame, h1: pd.DataFrame, h2: pd.DataFrame) -> str:
    out = []
    for tag, h in (("One", h1), ("Two", h2)):
        for hid, name in [("H1", "Hone"), ("H2", "Htwo"), ("H3_pb", "HthreePB"), ("H3_fiqa", "HthreeFQ"), ("H4_f100", "HfourA"), ("H4_f025", "HfourB")]:
            r = h[h.id == hid]
            if r.empty or pd.isna(r.iloc[0].estimate):
                continue
            r = r.iloc[0]
            out.append(macro(f"{name}{tag}", f"{sg(r.estimate)}"))
            out.append(macro(f"{name}{tag}CI", ci(r.ci_low, r.ci_high)))
            if "per_seed" in r and isinstance(r.per_seed, str):
                vals = [float(v.split("=")[1]) for v in r.per_seed.split(";")]
                out.append(macro(f"{name}{tag}Pos", str(sum(v > 0 for v in vals))))
    sec = R2 / "secondary"
    for key, file in [("Spear", "spearman_hypotheses.csv"), ("Oracle", "prior_oracle_hypotheses.csv"), ("EM", "prior_em_hypotheses.csv"),
                      ("Pol", "../polarity_hypotheses.csv"), ("AllAgree", "allagree_hypotheses.csv")]:
        h = pd.read_csv(sec / file).set_index("id")
        for hid, name in [("H1", "Hone"), ("H2", "Htwo")]:
            if hid in h.index and not pd.isna(h.loc[hid, "estimate"]):
                out.append(macro(f"{name}{key}", sg(h.loc[hid, "estimate"])))
                out.append(macro(f"{name}{key}CI", ci(h.loc[hid, "ci_low"], h.loc[hid, "ci_high"])))
    p = pd.read_csv(sec / "probe_check.csv")
    t = p[p.fraction == 1.0].groupby("model").probe_test_macro_f1.mean()
    out.append(macro("ProbeGapPB", sg(t["finbert"] - t["bert"])))
    d = p.groupby("model").head_minus_probe_val.mean()
    out.append(macro("HeadOverProbeBert", f3(d["bert"])))
    out.append(macro("HeadOverProbeFin", f3(d["finbert"])))
    # strategy-level gaps and scores used in the text (round 2)
    tag = {"head_only": "Lin", "head_only_mlp": "Mlp", "lora": "Lora"}
    for k, t in tag.items():
        for frac, ft in ((1.0, "Full"), (0.25, "Quarter"), (0.05, "Five")):
            for ev, sub, et in (("pb_test", "all", "PB"), ("fiqa", "primary", "FQ"), ("fiqa", "primary_headline", "FQH"), ("fiqa", "primary_post", "FQP")):
                c = cell(s2, ev, sub, k, frac)
                if c is None:
                    continue
                out.append(macro(f"Gap{t}{et}{ft}", sg(c.gap_mean)))
                out.append(macro(f"Gap{t}{et}{ft}CI", ci(c.gap_ci_low, c.gap_ci_high)))
                out.append(macro(f"Bert{t}{et}{ft}", f3(c.baseline_f1_mean)))
                out.append(macro(f"Fin{t}{et}{ft}", f3(c.treatment_f1_mean)))
    # neutral share on FiQA primary posts and headlines, 100%, per strategy and model
    pr = pd.read_csv(R2 / "predictions.csv", usecols=["model", "fraction", "strategy", "eval_set", "text_type", "is_primary", "pred"])
    f = pr[(pr.eval_set == "fiqa") & pr.is_primary & (pr.fraction == 1.0)]
    share = f.assign(n=f.pred.eq("neutral")).groupby(["strategy", "text_type", "model"]).n.mean()
    for (k, tt, m), v in share.items():
        out.append(macro(f"Neu{tag[k]}{'Post' if tt == 'post' else 'Head'}{'Bert' if m == 'bert' else 'Fin'}", f"{100 * v:.0f}\\%"))
    # LoRA collapse check (round-1 config, lr 3e-3)
    cc = pd.read_csv(ROOT / "outputs" / "parity" / "collapse_check.csv")
    for frac, ft in ((1.0, "Full"), (0.25, "Quarter")):
        d = cc[cc.fraction == frac]
        out.append(macro(f"Collapse{ft}Here", str(int((d.here_val_f1 < 0.26).sum()))))
        out.append(macro(f"Collapse{ft}One", str(int((d.round1_val_f1 < 0.26).sum()))))
        out.append(macro(f"Collapse{ft}N", str(len(d))))
    q = cc[cc.fraction == 0.25]
    out.append(macro("CollapseQuarterMaxDiff", f"{(q.here_val_f1 - q.round1_val_f1).abs().max():.3f}".replace("0.", ".", 1)))
    # rank correlation (A2) per text type, 100%
    sp = pd.read_csv(R2 / "secondary" / "spearman_summary.csv")
    for k, t in tag.items():
        for sub, st in (("primary_headline", "Head"), ("primary_post", "Post")):
            d = sp[(sp.strategy == k) & (sp.fraction == 1.0) & (sp.subgroup == sub)]
            if d.empty:
                continue
            r = d.iloc[0]
            out.append(macro(f"Rho{t}{st}Gap", sg(r.gap_mean)))
            out.append(macro(f"Rho{t}{st}GapCI", ci(r.gap_ci_low, r.gap_ci_high)))
            out.append(macro(f"Rho{t}{st}Bert", f3(r.baseline_rho_mean)))
            out.append(macro(f"Rho{t}{st}Fin", f3(r.treatment_rho_mean)))
    s_pb = s2[(s2.eval_set == "pb_test") & (s2.strategy == "head_only")].set_index("fraction")
    pt = p.groupby(["model", "fraction"]).probe_test_macro_f1.mean()
    out.append(macro("ProbeMinusHeadBertFull", sg(pt[("bert", 1.0)] - s_pb.loc[1.0, "baseline_f1_mean"])))
    out.append(macro("ProbeMinusHeadFinFull", sg(pt[("finbert", 1.0)] - s_pb.loc[1.0, "treatment_f1_mean"])))
    posts = sp[sp.subgroup == "primary_post"]
    out.append(macro("RhoPostCells", str(len(posts))))
    out.append(macro("RhoPostPos", str(int((posts.gap_mean > 0).sum()))))
    out.append(macro("RhoPostSig", str(int((posts.gap_ci_low > 0).sum()))))
    heads = sp[sp.subgroup == "primary_headline"]
    out.append(macro("RhoHeadPos", str(int((heads.gap_mean > 0).sum()))))
    out.append(macro("RhoHeadSig", str(int((heads.gap_ci_low > 0).sum()))))
    runs = pd.read_csv(R2 / "runs.csv")
    out.append(macro("NRunsTwo", f"{len(runs):,}"))
    return "".join(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s2 = load_summary(R2 / "summary.csv")
    h1 = pd.read_csv(R1 / "hypotheses.csv")
    h2 = pd.read_csv(R2 / "hypotheses.csv")
    (OUT / "tab_main.tex").write_text(main_table(s2))
    (OUT / "tab_full.tex").write_text(full_table(s2))
    (OUT / "tab_scores.tex").write_text(scores_table(s2))
    (OUT / "tab_hyp.tex").write_text(hyp_table(h1, h2))
    (OUT / "tab_diag.tex").write_text(diagnostics_table())
    (OUT / "tab_probe.tex").write_text(probe_table())
    (OUT / "tab_spearman.tex").write_text(spearman_table())
    (OUT / "numbers.tex").write_text(numbers(s2, h1, h2))
    print("wrote", *sorted(p.name for p in OUT.glob("*.tex")))


if __name__ == "__main__":
    main()
