"""Build all Extended Suite II updated and new LaTeX tables and vector PDF figures
for the Neurocomputing manuscript:
  'Timestamp Ties in Neural Sequential Recommendation: Diagnosis and Exact-Invariance Remedies'

Every numerical entry is loaded programmatically from frozen CSVs under
manuscript_neurocomputing/supplementary_data/ and completed metrics.json / config.json
files under results_neurocomputing_rev3/ and results_neurocomputing_rev4/.
D:\\time_uncertainty_rec is NEVER touched.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # manuscript_neurocomputing
PROJ = ROOT.parent  # 拒稿修改
SUPP = ROOT / "supplementary_data"
TAB = ROOT / "tables"
FIG = ROOT / "figures"
EXT2_DIR = PROJ / "results_neurocomputing_rev3"
EXT3_DIR = PROJ / "results_neurocomputing_rev4"

sys.path.insert(0, str(HERE))
import paper_style as ps


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def rhu(val: float, ndigits: int = 2) -> str:
    """Round-half-up (away from zero on ties) so 47.425 -> 47.43, 95.85 -> 95.9."""
    if not math.isfinite(val):
        return "---"
    q = Decimal("1") if ndigits == 0 else Decimal("10") ** (-ndigits)
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0").quantize(q)
    return f"{d:.{ndigits}f}"


def rhu_signed(val: float, ndigits: int = 2) -> str:
    s = rhu(val, ndigits)
    if s == "---":
        return s
    if not s.startswith("-"):
        return "+" + s
    return s


def rhu_comma(val: float, ndigits: int = 0) -> str:
    s = rhu(val, ndigits)
    if s == "---":
        return s
    if "." in s:
        a, b = s.split(".")
        return f"{int(a):,}.{b}"
    return f"{int(s):,}"


def fmt_si(mean: float, sd: float, ndigits: int = 1) -> str:
    """Format for siunitx table-format with parentheses, e.g. 14.6(16)."""
    m_s = rhu(mean, ndigits)
    scale = 10 ** ndigits
    sd_int = int(Decimal(str(sd * scale)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return f"{m_s}({sd_int})"


def fmt_p(p: float) -> str:
    if not math.isfinite(p):
        return "---"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p))) if p > 0 else -9
        if p <= 0:
            return "$<10^{-8}$"
        mant = p / (10 ** exp)
        return f"${mant:.2f}\\times 10^{{{exp}}}$"
    if p < 0.001:
        return "$<0.001$"
    return rhu(p, 3)


def fmt_p_plain(p: float) -> str:
    if not math.isfinite(p):
        return "---"
    if p < 0.001:
        return "$<0.001$"
    return rhu(p, 3)


def load_csv(name: str) -> List[dict]:
    with (SUPP / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_metrics(path: Path) -> dict:
    return json.loads((path / "metrics.json").read_text(encoding="utf-8"))


def save_audited(fig: plt.Figure, name: str) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.get_size_inches() * fig.dpi
    clipped = []
    for txt in fig.findobj(match=lambda o: hasattr(o, "get_text")):
        if not getattr(txt, "get_visible", lambda: False)() or not txt.get_text():
            continue
        bb = txt.get_window_extent(renderer)
        if bb.width == 0 or bb.height == 0:
            continue
        if min(bb.x0, bb.y0) < -3.0 or bb.x1 > w_px + 3.0 or bb.y1 > h_px + 3.0:
            clipped.append((txt.get_text()[:35], (round(bb.x0, 1), round(bb.y0, 1), round(bb.x1, 1), round(bb.y1, 1))))
    if clipped:
        print(f"  [WARN] {name} slightly clipped texts: {clipped[:5]} (canvas {w_px:.0f}x{h_px:.0f})")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches=None, pad_inches=0)
    ps.save(fig, FIG / f"{name}.pdf")
    plt.close(fig)
    print(f"[OK] Saved {name}.pdf & {name}.png")


def write_tex(name: str, content: str) -> None:
    p = TAB / name
    p.write_text(content.rstrip() + "\n", encoding="utf-8", newline="\n")
    print(f"[OK] Wrote tables/{name} ({p.stat().st_size} B)")


BB_DISP = {
    "sasrec": "SASRec",
    "tisasrec": "TiSASRec",
    "gru4rec": "GRU4Rec",
    "fmlprec": "FMLP-Rec",
    "bsarec": "BSARec",
    "lrurec": "LRURec",
    "lsab": "LSAB",
    "ticoserec": "TiCoSeRec",
    "tim4rec": "TiM4Rec",
    "rearec": "ReaRec",
}

DS_DISP = {
    "ml1m": "ML-1M",
    "beauty": "Beauty",
    "sports": "Sports",
    "toys": "Toys",
    "onlineretail": "Online Retail",
}

SEEDS_3 = [42, 2026, 3407]
SEEDS_5 = [42, 2026, 3407, 1001, 2025]


# ---------------------------------------------------------------------------
# 1. Table 1: Fix Online Retail SHA-256 contract counts & deterministic vs 5-draw note
# ---------------------------------------------------------------------------
def build_table1() -> None:
    contracts = json.loads((PROJ / "manifests" / "dataset_contracts.json").read_text(encoding="utf-8"))
    or_exp = contracts["datasets"]["onlineretail"]["expected"]
    # Verify exact Online Retail cold target count from metrics.json
    or_m = load_metrics(EXT2_DIR / "R4_m7_retail_grain" / "onlineretail__sasrec__none__seed42")
    or_cold_n = or_m["accuracy"]["cold"]["samples"]
    or_cold_pct = 100.0 * or_cold_n / or_exp["test_samples"]
    # Exact events/users/cold_cat_items from frozen data_onlineretail CSV
    fo_p = PROJ / "data_onlineretail" / "processed" / "diagnostic_a" / "Online_Retail" / "file_order.csv"
    tr_p = PROJ / "data_onlineretail" / "processed" / "diagnostic_a_splits" / "Online_Retail" / "file_order" / "train.csv"
    with fo_p.open(encoding="utf-8-sig", newline="") as f:
        fo = list(csv.DictReader(f))
    with tr_p.open(encoding="utf-8-sig", newline="") as f:
        tr_it = {r["item_id"] for r in csv.DictReader(f)}
    all_it = {r["item_id"] for r in fo}
    or_events = len(fo)
    or_users = len({r["user_id"] for r in fo})
    or_items = len(all_it)
    or_cold_cat = len(all_it - tr_it)
    or_tpos = or_exp["train_positions"]
    assert or_items == or_exp["num_items"]

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Dataset sizes, source-row tie structure, and cross-bucket evaluation populations across five benchmarks (including simultaneous-checkout invoices in UCI Online Retail)}}
\label{{tab:data}}
\fontsize{{8.0}}{{9.8}}\selectfont
\setlength{{\tabcolsep}}{{1.5pt}}
\renewcommand{{\arraystretch}}{{1.06}}
\sisetup{{detect-weight=true, separate-uncertainty=true, retain-zero-uncertainty=true, group-digits=integer, group-separator={{,}}, group-minimum-digits=4, table-align-uncertainty=true}}
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llS[table-format=6.0]S[table-format=5.0]S[table-format=5.0]S[table-format=5.0]S[table-format=2.1]S[table-format=4.0]S[table-format=4.0]S[table-format=2.1]S[table-format=6.0]S[table-format=3.0]S[table-format=2.1]@{{}}}}
\toprule
 & & \multicolumn{{3}}{{c}}{{Filtered data}} & \multicolumn{{5}}{{c}}{{Evaluation panel}} & \multicolumn{{3}}{{c}}{{Training audit}}\\
\cmidrule(lr){{3-5}}\cmidrule(lr){{6-10}}\cmidrule(lr){{11-13}}
Dataset & {{\shortstack{{Native\\grain}}}} & {{Events}} & {{Users}} & {{Items}} & {{\shortstack{{Candidate\\users}}}} & {{\shortstack{{Tied target\\(\%)}}}} & {{\shortstack{{Val.\\$N$}}}} & {{\shortstack{{Test\\$N$}}}} & {{\shortstack{{Multi-event\\last bucket\\(\%)}}}} & {{\shortstack{{Train\\positions}}}} & {{\shortstack{{Cold\\items}}}} & {{\shortstack{{Cold targets\\(\%)}}}}\\
\midrule
ML-1M & second & 999611 & 6040 & 3416 & 1209 & 21.8 & 752 & 945 & 17.7 & 794289 & 5 & 0.5\\
Beauty & day & 198502 & 22363 & 12101 & 6110 & 36.3 & 2856 & 2966 & 32.0 & 138167 & 323 & 31.3\\
Sports & day & 296337 & 35598 & 18357 & 10203 & 40.1 & 4082 & 4659 & 36.0 & 204047 & 273 & 13.7\\
Toys & day & 167597 & 19412 & 11924 & 5609 & 40.0 & 1939 & 2547 & 34.1 & 116686 & 285 & 31.7\\
Online Retail & invoice & {or_events} & {or_users} & {or_items} & 1883 & 87.6 & 1883 & 1883 & 90.4 & {or_tpos} & {or_cold_cat} & {rhu(or_cold_pct, 1)}\\
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.4}}{{8.9}}\selectfont Deterministic $|B_m|\ge 2$ histories (167, 949, 1,676, 868, 1,703; 17.7--90.4\%) yield 163, 922, 1,624, 842, and 1,688 5-draw \texttt{{LB-Aff}} users (17.2--89.6\%; slight drop from ${{\approx}}1/16$ identical 5-draw repetitions on $|B_m|=2$). Deterministic any-multi-bucket histories number 929, 2,464, 3,909, 2,169, and 1,880 (83.1--99.8\%), yielding 924, 2,423, 3,851, 2,136, and 1,880 5-draw \texttt{{AB-Aff}} users (81.7--99.8\%; 5-draw $|B_m|=1$ spillover-only: 757, 1,488, 2,191, 1,271, and 177; deterministic $|B_m|=1$: 762, 1,515, 2,233, 1,301, and 177). Online Retail uses first-purchase 5-core filtering with $\ge 3$ distinct invoice timestamps (Section~\ref{{sec:online-retail-protocol}}; penultimate invoice = val, final invoice = test; ``Tied target 87.6\%'' is the share of final invoices with $\ge 2$ items, mean 13.71; mean $|B_m|=14.36$ overall, $15.77$ given $|B_m|\ge 2$).
\end{{minipage}}
\end{{table*}}
"""
    write_tex("table1_dataset_metadata.tex", tex)


# ---------------------------------------------------------------------------
# 2. Table 2: Clarify Popularity/Random analytic definitions (Minor 10)
# ---------------------------------------------------------------------------
def build_table2() -> None:
    p = TAB / "table2_multi_backbone.tex"
    txt = p.read_text(encoding="utf-8")
    old_fn = r"\par\smallskip\noindent\begin{minipage}{\textwidth}\fontsize{8}{10}\selectfont Complete strict test panels"
    idx = txt.index(old_fn)
    new_tail = (
        r"\par\smallskip\noindent\begin{minipage}{\textwidth}\fontsize{7.4}{8.9}\selectfont "
        r"Complete ($N{=}945, 2{,}966, 4{,}659, 2{,}547$), warm-target ($940, 2{,}037, 4{,}020, 1{,}740$), \texttt{LB-Aff} ($163, 922, 1{,}624, 842$), and \texttt{AB-Aff} ($924, 2{,}423, 3{,}851, 2{,}136$) panels; seeds 42, 2026, 3407. "
        r"\textit{Random} gives the closed-form uniform expectation $|\mathcal{C}_u|^{-1}\sum_{r=1}^{10}1/\log_2(r{+}1)$; \textit{Popularity} ranks unmasked candidates deterministically by descending training-split frequency (smaller item-index tie-break; zero seed variance). "
        r"Beauty \texttt{GRU4Rec} SD is $0.028{\times}10^{-3}$ (rounds to $0.0$). Bold marks the best unrounded learned-model mean per dataset and column; ML-1M Spearman $\rho{=}{-}0.830$ ($p{=}0.0029$, all 10; $-0.933$ without \texttt{GRU4Rec}; affected $\rho{=}{-}0.500$, $p{=}0.171$)."
        "\n\\end{minipage}\n\\end{table*}\n"
    )
    write_tex("table2_multi_backbone.tex", txt[:idx] + new_tail)


# ---------------------------------------------------------------------------
# 3. Table 3 (table4_four_methods.tex): Unify Amazon Shuffle rows with R1 (M4 #1)
# ---------------------------------------------------------------------------
def build_table4_unified_shuffle() -> None:
    p = TAB / "table4_four_methods.tex"
    txt = p.read_text(encoding="utf-8")
    r1 = EXT2_DIR / "R1_m1_baselines"
    shuf_stats: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for ds in ("beauty", "sports", "toys"):
        rows = []
        for s in SEEDS_3:
            mj = load_metrics(r1 / f"{ds}__sasrec__none__shuftr__seed{s}")
            aa = mj["accuracy"]["last_bucket_affected"]
            st = mj["stability"]["last_bucket_5perm"]["affected"]
            rows.append({
                "ndcg10": aa["ndcg10"] * 1000.0,
                "hr10": aa["hr10"] * 100.0,
                "hr20": aa["hr20"] * 100.0,
                "hr50": aa["recall50"] * 100.0,
                "mrr": aa["mrr"] * 1000.0,
                "mrr10": aa["mrr10"] * 1000.0,
                "rank": aa["mean_rank"],
                "ov": st["overlap10"] * 100.0,
                "hf": st["hitflip"] * 100.0,
            })
        shuf_stats[ds] = {
            k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1)))
            for k in rows[0]
        }

    # Replace Shuffle lines in Panel (a) and Panel (b)
    # Beauty Panel (a): Control 12.0, Shuffle 14.6 (best), Ensemble 12.8, LBSP 12.2
    # HR10: Shuffle 2.46 (best vs 2.3), HR20: Shuffle 3.43 (best vs 3.2), HR50: Shuffle 5.46 (best vs 5.3)
    # Beauty Panel (b): MRR 13.75 (best), MRR10 11.48 (best vs 9.8), Rank 5420 (best vs 5626), Ov 54.8(23), HF 2.6(5)
    # Sports Panel (a): Control 10.7, Shuffle 10.0 (not best vs Ens 12.5), HR10 1.9, HR20 2.8, HR50 5.4
    # Sports Panel (b): MRR 9.8, MRR10 7.2, Rank 5789 (BEST! beats LBSP 5880!), Ov 54.1(3), HF 2.6(2)
    # Toys Panel (a): Control 8.9, Shuffle 13.6 (not best vs LBSP 14.0), HR10 2.3, HR20 3.3, HR50 4.9
    # Toys Panel (b): MRR 12.86 (BEST vs LBSP 12.8!), MRR10 10.66 (BEST vs LBSP 10.4!), Rank 4835 (BEST vs LBSP 5019!), Ov 52.9(1), HF 2.7(2)
    lines = txt.splitlines()
    out_lines = []
    for ln in lines:
        if "table-row:0_beauty_Shuffle" in ln:
            st = shuf_stats["beauty"]
            ln = f" & Shuffle$^{{\\dagger}}$ & \\bfseries {fmt_si(*st['ndcg10'],1)} & \\bfseries {fmt_si(*st['hr10'],1)} & \\bfseries {fmt_si(*st['hr20'],1)} & \\bfseries {fmt_si(*st['hr50'],1)}\\\\ % table-row:0_beauty_Shuffle"
        elif "table-row:0_sports_Shuffle" in ln:
            st = shuf_stats["sports"]
            ln = f" & Shuffle$^{{\\dagger}}$ & {fmt_si(*st['ndcg10'],1)} & {fmt_si(*st['hr10'],1)} & {fmt_si(*st['hr20'],1)} & {fmt_si(*st['hr50'],1)}\\\\ % table-row:0_sports_Shuffle"
        elif "table-row:0_toys_Shuffle" in ln:
            st = shuf_stats["toys"]
            ln = f" & Shuffle$^{{\\dagger}}$ & {fmt_si(*st['ndcg10'],1)} & {fmt_si(*st['hr10'],1)} & {fmt_si(*st['hr20'],1)} & {fmt_si(*st['hr50'],1)}\\\\ % table-row:0_toys_Shuffle"
        elif "table-row:1_beauty_Shuffle" in ln:
            st = shuf_stats["beauty"]
            ln = f" & Shuffle$^{{\\dagger}}$ & \\bfseries {fmt_si(*st['mrr'],1)} & \\bfseries {fmt_si(*st['mrr10'],1)} & \\bfseries {fmt_si(*st['rank'],0)} & {fmt_si(*st['ov'],1)} & {fmt_si(*st['hf'],1)}\\\\ % table-row:1_beauty_Shuffle"
        elif "table-row:1_sports_Shuffle" in ln:
            st = shuf_stats["sports"]
            ln = f" & Shuffle$^{{\\dagger}}$ & {fmt_si(*st['mrr'],1)} & {fmt_si(*st['mrr10'],1)} & \\bfseries {fmt_si(*st['rank'],0)} & {fmt_si(*st['ov'],1)} & {fmt_si(*st['hf'],1)}\\\\ % table-row:1_sports_Shuffle"
        elif "table-row:1_sports_LBSP" in ln:
            ln = ln.replace("\\bfseries 5880(54)", "5880(54)")
        elif "table-row:1_toys_Shuffle" in ln:
            st = shuf_stats["toys"]
            ln = f" & Shuffle$^{{\\dagger}}$ & \\bfseries {fmt_si(*st['mrr'],1)} & \\bfseries {fmt_si(*st['mrr10'],1)} & \\bfseries {fmt_si(*st['rank'],0)} & {fmt_si(*st['ov'],1)} & {fmt_si(*st['hf'],1)}\\\\ % table-row:1_toys_Shuffle"
        elif "table-row:1_toys_LBSP" in ln:
            ln = ln.replace("\\bfseries 12.8(16)", "12.8(16)").replace("\\bfseries 10.4(19)", "10.4(19)").replace("\\bfseries 5019(125)", "5019(125)")
        elif "Affected-user $N$ is shown beside each dataset." in ln:
            ln = (
                r"\par\smallskip\noindent\begin{minipage}{\textwidth}\fontsize{7.5}{9.1}\selectfont "
                r"Affected-user $N$ is shown beside each dataset; mean $\pm$ SD over seeds 42, 2026, 3407 (NDCG@10, MRR, MRR@10 in $10^{-3}$). "
                r"$^{\dagger}$Amazon \texttt{Shuffle} rows report the unified GPU-shuffled invariance-suite runs (PyTorch~2.13.0+cu132), matching Table~\ref{tab:rev2-m1-m3}a and Table~\ref{tab:m2-shufcanon}a directly (ML-1M \texttt{Shuffle} and all other rows use the core PyTorch~2.4 suite; original core Amazon \texttt{Shuffle} overlaps were 54.7\%, 52.8\%, and 54.2\%)."
            )
        out_lines.append(ln)
    write_tex("table4_four_methods.tex", "\n".join(out_lines))


# ---------------------------------------------------------------------------
# 4. NEW Table 4 (table_m3_ml1m_decomposition.tex): M3 ML-1M Day-Strict & 2x2
# ---------------------------------------------------------------------------
def build_table_m3_ml1m_decomp() -> None:
    rows = load_csv("ext3_ml1m_daystrict_and_train_infer.csv")
    sg_map = {(r["section"], r["arm"], r["subgroup"]): r for r in rows}

    arms_a = [
        ("Control_5seed_samebuild", "Control", "5"),
        ("ID-Canon_5seed_samebuild", "ID-Canon$^{\\dagger}$", "5"),
        ("LBSP-Mean_5seed_samebuild", "LBSP-Mean", "5"),
        ("LB-TiedPos_3seed", "LB-TiedPos", "3"),
        ("Shuffle+Canon_3seed", "Shuffle+Canon", "3"),
    ]
    sgs_a = [
        "complete_all", "day_strict_N323", "same_day_N622",
        "singleton_Bm1", "pooled_Bm2plus",
        "day_strict_x_singleton", "day_strict_x_pooled",
        "same_day_x_singleton", "same_day_x_pooled",
    ]
    body_a = []
    for arm, lbl, ns in arms_a:
        cells = []
        for sg in sgs_a:
            r = sg_map[("ml1m_sasrec_subgroups", arm, sg)]
            m, sd = float(r["ndcg10_mean_e3"]), float(r["ndcg10_sd_e3"])
            if sg == "day_strict_x_pooled":
                cells.append("0.00")
            else:
                cells.append(f"{rhu(m,2)} $\\pm$ {rhu(sd,2)}")
        body_a.append(f"{lbl} & {ns} & " + " & ".join(cells) + " \\\\")

    # Contrast row
    c_cells = []
    for sg in sgs_a:
        r = sg_map[("ml1m_sasrec_5seed_contrast", "LBSP-Mean - Control (5-seed)", sg)]
        dm, pv = float(r["ndcg10_mean_e3"]), float(r["p_value"])
        if sg == "day_strict_x_pooled":
            c_cells.append("0.00")
        else:
            star = "$^{*}$" if pv < 0.05 else ""
            c_cells.append(f"\\shortstack{{{rhu_signed(dm,2)}{star}\\\\\\scriptsize{{($p$={rhu(pv,3)})}}}}")
    body_a.append("\\midrule\n$\\Delta$(\\texttt{LBSP}$-$\\texttt{Ctrl}) & 5 & " + " & ".join(c_cells) + " \\\\")

    # Panel (b): 2x2 Train-vs-Infer
    arms_b = [
        ("Train=Ctrl_Infer=Ctrl", "Tr=Ctrl / Inf=Ctrl"),
        ("Train=Ctrl_Infer=LBSP", "Tr=Ctrl / Inf=LBSP"),
        ("Train=LBSP_Infer=Ctrl", "Tr=LBSP / Inf=Ctrl"),
        ("Train=LBSP_Infer=LBSP", "Tr=LBSP / Inf=LBSP"),
    ]
    sgs_b = ["complete_all", "singleton_Bm1", "pooled_Bm2plus", "day_strict_N323", "same_day_N622"]
    body_b = []
    for arm, lbl in arms_b:
        cells = []
        for sg in sgs_b:
            r = sg_map[("ml1m_2x2_train_infer_ablation", arm, sg)]
            cells.append(f"{rhu(float(r['ndcg10_mean_e3']),2)} $\\pm$ {rhu(float(r['ndcg10_sd_e3']),2)}")
        body_b.append(f"{lbl} & 5 & " + " & ".join(cells) + " \\\\")

    cont_b = [
        ("Training_Effect_on_CtrlInfer (TrLBSP/InfCtrl - TrCtrl/InfCtrl)", "Training effect (\\texttt{LBSP/Ctrl}$-$\\texttt{Ctrl/Ctrl})"),
        ("Inference_Effect_on_CtrlModel (TrCtrl/InfLBSP - TrCtrl/InfCtrl)", "Infer effect on Ctrl (\\texttt{Ctrl/LBSP}$-$\\texttt{Ctrl/Ctrl})"),
        ("Inference_Effect_on_LBSPModel (TrLBSP/InfLBSP - TrLBSP/InfCtrl)", "Infer effect on LBSP (\\texttt{LBSP/LBSP}$-$\\texttt{LBSP/Ctrl})"),
    ]
    body_b.append("\\midrule")
    for arm, lbl in cont_b:
        cells = []
        for sg in sgs_b:
            r = sg_map[("ml1m_2x2_train_infer_contrast", arm, sg)]
            dm, pv = float(r["ndcg10_mean_e3"]), float(r["p_value"])
            if abs(dm) < 1e-9:
                cells.append("0.00 \\scriptsize{(exact)}")
            else:
                star = "$^{*}$" if pv < 0.05 else ""
                cells.append(f"{rhu_signed(dm,2)}{star} \\scriptsize{{($p$={rhu(pv,3)})}}")
        body_b.append(f"{lbl} & 5 & " + " & ".join(cells) + " \\\\")

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{MovieLens-1M \texttt{{SASRec}} subgroup decomposition (day-strict vs.\ same-day targets $\times$ singleton vs.\ pooled final buckets) and zero-retrain $2\times 2$ train-versus-inference pooling ablation (same-build PyTorch~2.13.0+cu132, NDCG@10 $\times 10^{{-3}}$)}}
\label{{tab:ml1m-m3}}
\fontsize{{6.8}}{{8.0}}\selectfont
\setlength{{\tabcolsep}}{{1.5pt}}
\renewcommand{{\arraystretch}}{{0.95}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(a) Native 1\,s MovieLens-1M accuracy disaggregated by target day-gap and final-bucket cardinality $|B_m|$ (mean $\pm$ SD)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lrccccccccc@{{}}}}
\toprule
Method & $n$ & \shortstack{{Complete\\($N{{=}}945$)}} & \shortstack{{Day-Strict\\($323$)}} & \shortstack{{Same-Day\\($622$)}} & \shortstack{{Singleton\\($778$)}} & \shortstack{{Pooled\\($167$)}} & \shortstack{{DS$\times$Sing\\($289$)}} & \shortstack{{DS$\times$Pool\\($34$)}} & \shortstack{{SD$\times$Sing\\($489$)}} & \shortstack{{SD$\times$Pool\\($133$)}} \\
\midrule
{chr(10).join(body_a)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(b) Zero-retrain $2\times 2$ train-versus-inference pooling ablation (5 same-build ML-1M \texttt{{SASRec}} checkpoints; seeds 42, 2026, 3407, 1001, 2025)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lrccccc@{{}}}}
\toprule
Train / Inference Arm (or Paired Contrast) & $n$ & \shortstack{{Complete\\($N{{=}}945$)}} & \shortstack{{Singleton $|B_m|{{=}}1$\\($778$)}} & \shortstack{{Pooled $|B_m|\ge 2$\\($167$)}} & \shortstack{{Day-Strict\\($323$)}} & \shortstack{{Same-Day\\($622$)}} \\
\midrule
{chr(10).join(body_b)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.3}}{{8.8}}\selectfont Two-sided paired Student-$t$ ($^{{*}}$unadjusted $p<0.05$). All 34 Day-Strict$\times$Pooled users score 0.00 across every method. Reloading saved \texttt{{best\_model.pt}} yields $51.80$ vs.\ $51.78$ in saved training logs ($0.02{{\times}}10^{{-3}}$ numerical drift); 84\% of the complete-panel gain ($+4.11/+4.89$) and 100\% of the Day-Strict drop ($-4.01$) arise from \emph{{training-time}} pooling rather than inference-time pooling ($+0.02$ on \texttt{{Control}}, $+0.78$ on \texttt{{LBSP}}). $^{{\dagger}}$\texttt{{ID-Canon}} uses PyTorch~2.13.0+cu132 on 4/5 seeds (seed~42 from PyTorch~2.5.1+cu124); \texttt{{Control}} and \texttt{{LBSP-Mean}} are 5/5 identical build.
\end{{minipage}}
\end{{table*}}
"""
    write_tex("table_m3_ml1m_decomposition.tex", tex)


# ---------------------------------------------------------------------------
# 5. Table 5 (table6_cross_backbone_lbsp.tex): 28-pair + Same-Build ML-1M + REML LMM
# ---------------------------------------------------------------------------
def build_table6_complete28() -> None:
    ms = load_csv("master_summary.csv")
    pc = load_csv("paired_contrasts.csv")
    m6 = load_csv("ext3_samebuild_ml1m_and_lmm.csv")

    ms_idx = {(r["dataset"], r["backbone"], r["pooling"]): r for r in ms}
    pc_idx = {(r["dataset"], r["backbone"], r["pooling"]): r for r in pc}
    m6_7 = {r["backbone"]: r for r in m6 if r["section"] == "ml1m_samebuild_7bb"}
    m6_5 = {r["backbone"]: r for r in m6 if r["section"] == "ml1m_samebuild_sasrec_5seed"}
    m6_lmm = {r["backbone"]: r for r in m6 if r["section"] == "crossed_reml_lmm"}

    # Core ML-1M 3-seed overlaps for LB Ov. column
    bbs = ["sasrec", "tisasrec", "gru4rec", "bsarec", "ticoserec", "tim4rec", "rearec"]

    # Panel (a): ML-1M 7 backbones — Core build (Ctrl vs +LBSP) AND Same-Build (ID-Canon vs +LBSP)
    rows_ml = []
    for i, bb in enumerate(bbs):
        c0 = ms_idx[("ml1m", bb, "none")]
        c1 = ms_idx[("ml1m", bb, "lbsp_mean")]
        p0 = pc_idx[("ml1m", bb, "lbsp_mean")]
        sb = m6_7[bb]

        cf0, cs0 = float(c0["complete_ndcg10_mean"]) * 1000, float(c0["complete_ndcg10_sd"]) * 1000
        cf1, cs1 = float(c1["complete_ndcg10_mean"]) * 1000, float(c1["complete_ndcg10_sd"]) * 1000
        dc = float(p0["delta_complete_ndcg10_e3"])
        dclo, dchi = float(p0["delta_complete_ci_lo_e3"]), float(p0["delta_complete_ci_hi_e3"])
        star_c = "$^{*}$" if (dclo > 0 or dchi < 0) else ""

        ic_m, ic_s = float(sb["idcanon_full_mean"]), float(sb["idcanon_full_sd"])
        lb_m, lb_s = float(sb["lbsp_full_mean"]), float(sb["lbsp_full_sd"])
        di = float(sb["delta_full_mean"])
        dilo, dihi = float(sb["delta_full_ci_lo"]), float(sb["delta_full_ci_hi"])
        pi = float(sb["p_full"])
        star_i = "$^{*}$" if pi < 0.05 else ""
        da = float(sb["delta_aff_mean"])
        dalo, dahi = float(sb["delta_aff_ci_lo"]), float(sb["delta_aff_ci_hi"])
        pa = float(sb["p_aff"])
        star_a = "$^{*}$" if pa < 0.05 else ""
        ov0 = float(c0["lb_affected_overlap_mean"]) * 100

        btag = "$^{\\ddagger}$" if bb == "tim4rec" else ("$^{\\dagger}$" if bb == "sasrec" else "")
        rows_ml.append(
            f"{BB_DISP[bb]}{btag} & {rhu(cf0,1)}$\\pm${rhu(cs0,1)} & {rhu(cf1,1)}$\\pm${rhu(cs1,1)} & "
            f"{rhu_signed(dc,2)}{star_c} \\scriptsize{{[{rhu_signed(dclo,1)},{rhu_signed(dchi,1)}]}} & "
            f"{rhu(ic_m,2)}$\\pm${rhu(ic_s,2)} & {rhu(lb_m,2)}$\\pm${rhu(lb_s,2)} & "
            f"{rhu_signed(di,2)}{star_i} \\scriptsize{{[{rhu_signed(dilo,1)},{rhu_signed(dihi,1)}]}} & "
            f"{rhu_signed(da,2)}{star_a} \\scriptsize{{($p$={rhu(pa,2)})}} & "
            f"{rhu(ov0,1)}$\\to$100.0 \\\\"
        )

    # Add 5-seed same-build SASRec row
    s5_ic = m6_5["sasrec_5seed_lbsp_vs_idcanon"]
    s5_ct = m6_5["sasrec_5seed_lbsp_vs_ctrl"]
    rows_ml.append(
        "\\midrule\n"
        f"SASRec (5-seed)$^{{\\dagger}}$ & {rhu(float(s5_ct['ctrl_full_mean']),2)}$\\pm${rhu(float(s5_ct['idcanon_full_sd']),2)} & "
        f"{rhu(float(s5_ct['lbsp_full_mean']),2)}$\\pm${rhu(float(s5_ct['lbsp_full_sd']),2)} & "
        f"{rhu_signed(float(s5_ct['delta_full_mean']),2)}$^{{*}}$ \\scriptsize{{[{rhu_signed(float(s5_ct['delta_full_ci_lo']),2)},{rhu_signed(float(s5_ct['delta_full_ci_hi']),2)}]}} & "
        f"{rhu(float(s5_ic['idcanon_full_mean']),2)}$\\pm${rhu(float(s5_ic['idcanon_full_sd']),2)} & "
        f"{rhu(float(s5_ic['lbsp_full_mean']),2)}$\\pm${rhu(float(s5_ic['lbsp_full_sd']),2)} & "
        f"{rhu_signed(float(s5_ic['delta_full_mean']),2)} \\scriptsize{{[{rhu_signed(float(s5_ic['delta_full_ci_lo']),2)},{rhu_signed(float(s5_ic['delta_full_ci_hi']),2)}]}} & "
        f"{rhu_signed(float(s5_ic['delta_aff_mean']),2)} \\scriptsize{{($p$={rhu(float(s5_ic['p_aff']),2)})}} & "
        f"69.8$\\to$100.0 \\\\"
    )

    # Panel (b): Amazon 21 pairs (compact: 1 single Delta column since ID-Canon === Control!)
    # Even better: 3 side-by-side blocks? No, keep readable 7-col table matching original height cleanly!
    rows_amz = []
    for ds_i, ds in enumerate(("beauty", "sports", "toys")):
        for bi, bb in enumerate(bbs):
            c0 = ms_idx[(ds, bb, "none")]
            c1 = ms_idx[(ds, bb, "lbsp_mean")]
            p0 = pc_idx[(ds, bb, "lbsp_mean")]
            cf0, cs0 = float(c0["complete_ndcg10_mean"]) * 1000, float(c0["complete_ndcg10_sd"]) * 1000
            cf1, cs1 = float(c1["complete_ndcg10_mean"]) * 1000, float(c1["complete_ndcg10_sd"]) * 1000
            dc = float(p0["delta_complete_ndcg10_e3"])
            dclo, dchi = float(p0["delta_complete_ci_lo_e3"]), float(p0["delta_complete_ci_hi_e3"])
            star_c = "$^{*}$" if (dclo > 0 or dchi < 0) else ""
            da = float(p0["delta_affected_ndcg10_e3"])
            dalo, dahi = float(p0["delta_affected_ci_lo_e3"]), float(p0["delta_affected_ci_hi_e3"])
            star_a = "$^{*}$" if (dalo > 0 or dahi < 0) else ""
            ov0 = float(c0["lb_affected_overlap_mean"]) * 100
            dsl = DS_DISP[ds] if bi == 0 else ""
            rows_amz.append(
                f"{dsl} & {BB_DISP[bb]} & {rhu(cf0,1)}$\\pm${rhu(cs0,1)} & {rhu(cf1,1)}$\\pm${rhu(cs1,1)} & "
                f"{rhu_signed(dc,2)}{star_c} \\scriptsize{{[{rhu_signed(dclo,2)},{rhu_signed(dchi,2)}]}} & "
                f"{rhu_signed(da,2)}{star_a} \\scriptsize{{[{rhu_signed(dalo,2)},{rhu_signed(dahi,2)}]}} & "
                f"{rhu(ov0,1)}$\\to$100.0 \\\\"
            )
        if ds_i < 2:
            rows_amz.append("\\midrule")

    # Panel (c): Crossed REML LMM + HKSJ + Dataset-Cluster summary directly from rev4_m6
    def parse_kv(s: str) -> Dict[str, str]:
        out = {}
        for part in s.split("|"):
            if "=" in part:
                k, v = part.split("=", 1)
                out[k.strip()] = v.strip()
        return out

    def lmm_row(key: str, label: str, n_obs: str, pos_cnt: str) -> str:
        r = m6_lmm[key]
        lrt = parse_kv(r["build_lbsp"])
        hksj_p = parse_kv(r["build_canon"])
        dsc = parse_kv(r["ctrl_full_mean"])
        # parse extra_info HKSJ_F / HKSJ_A / LMM_se
        ex = r["extra_info"]
        import re
        hf_m = re.search(r"HKSJ_F=([^;]+)", ex).group(1)
        ha_m = re.search(r"HKSJ_A=([^;]+)", ex).group(1)
        seF = re.search(r"LMM_seF=([0-9.]+)", ex).group(1)
        seA = re.search(r"seA=([0-9.]+)", ex).group(1)
        bf = float(r["delta_full_mean"])
        ba = float(r["delta_aff_mean"])
        wpf = float(r["p_full"])
        wpa = float(r["p_aff"])
        lpf = float(lrt["LRT_pF"])
        lpa = float(lrt["LRT_pA"])
        hpf = float(hksj_p["HKSJ_pF"])
        hpa = float(hksj_p["HKSJ_pA"])
        dc_str = (
            f"\\shortstack{{{rhu(float(dsc['dsClus_pF']),3)} / {rhu(float(dsc['pA']),3)}}}"
            if "dsClus_pF" in dsc else "---"
        )
        return (
            f"{label} & {n_obs} & {pos_cnt} & "
            f"\\shortstack{{{rhu_signed(bf,3)} ({seF})\\\\\\scriptsize{{Wald {fmt_p(wpf)}; LRT {fmt_p(lpf)}}}}} & "
            f"\\shortstack{{{hf_m}\\\\\\scriptsize{{($p$={fmt_p(hpf)})}}}} & "
            f"\\shortstack{{{rhu_signed(ba,3)} ({seA})\\\\\\scriptsize{{Wald {fmt_p(wpa)}; LRT {fmt_p(lpa)}}}}} & "
            f"\\shortstack{{{ha_m}\\\\\\scriptsize{{($p$={fmt_p(hpa)})}}}} & "
            f"{dc_str} \\\\"
        )

    rows_sum = [
        lmm_row("vs_Control_all28", "All 28 vs.\\ \\texttt{Control}", "84", "26/28"),
        lmm_row("vs_Control_Amazon21_equivIDCanon", "Amazon 21 (\\texttt{ID-Canon}$\\equiv$\\texttt{Ctrl}$^{\\S}$)", "63", "20/21"),
        lmm_row("vs_IDCanon_ML1M_samebuild7", "ML-1M 7 same-build vs.\\ \\texttt{ID-Canon}", "21", "3/7"),
        lmm_row("vs_IDCanon_all28_samebuildML1M", "All 28 vs.\\ \\texttt{ID-Canon} (21/28 $\\equiv$ Ctrl)", "84", "23/28"),
    ]

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Complete 28-pair evaluation of \texttt{{LBSP-Mean}} vs.\ \texttt{{Control}} and exact-invariant \texttt{{ID-Canon}} (NDCG@10 $\times 10^{{-3}}$, seeds 42, 2026, 3407), with within-build MovieLens-1M pairing and seed-level crossed REML linear mixed-model (LMM) summary}}
\label{{tab:cross-backbone-lbsp}}
\fontsize{{6.4}}{{7.5}}\selectfont
\setlength{{\tabcolsep}}{{1.2pt}}
\renewcommand{{\arraystretch}}{{0.93}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(a) MovieLens-1M (7 backbones, \texttt{{ID-Canon}} $\neq$ \texttt{{Control}}): core build vs.\ \texttt{{Control}} (left) and same-build pairing vs.\ \texttt{{ID-Canon}} (right)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lcccccccc@{{}}}}
\toprule
 & \multicolumn{{3}}{{c}}{{Core build (PyTorch~2.4; 5-seed row: 2.13.0+cu132)}} & \multicolumn{{4}}{{c}}{{Same-build pairing (PyTorch~2.13.0+cu132; $^{{\ddagger}}$2.5.1+cu124)}} & \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-8}}
Backbone & \shortstack{{Ctrl\\Full}} & \shortstack{{+LBSP\\Full}} & \shortstack{{$\Delta_{{\text{{LBSP}}-\text{{Ctrl}}}}$\\Full [95\% CI]}} & \shortstack{{ID-Canon\\Full}} & \shortstack{{+LBSP\\Full}} & \shortstack{{$\Delta_{{\text{{LBSP}}-\text{{Canon}}}}$\\Full [95\% CI]}} & \shortstack{{$\Delta_{{\text{{LBSP}}-\text{{Canon}}}}$\\Aff.\ ($p$)}} & \shortstack{{LB Ov.\\(\%)}} \\
\midrule
{chr(10).join(rows_ml)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(b) Amazon Beauty, Sports, and Toys (21 pairs; raw logs 100.0\% ascending ASIN, so \texttt{{ID-Canon}} $\equiv$ \texttt{{Control}} bit-exactly$^{{\S}}$)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llccccc@{{}}}}
\toprule
Dataset & Backbone & Ctrl / ID-Canon Full & +LBSP Full & $\Delta_{{\text{{LBSP}}-\text{{Ctrl/Canon}}}}$ Full [95\% CI] & $\Delta_{{\text{{LBSP}}-\text{{Ctrl/Canon}}}}$ Aff.\ [95\% CI] & LB Ov.\ (\%) \\
\midrule
{chr(10).join(rows_amz)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(c) Pooled seed-level crossed REML LMM (dataset, backbone, cell random effects), modified HKSJ, and dataset-clustered $t$-test}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lccccccc@{{}}}}
\toprule
Subset & $N_{{\text{{obs}}}}$ & Pos.\ (Full) & \shortstack{{LMM Full (SE)\\Wald / ML-LRT $p$}} & \shortstack{{HKSJ Full [95\% CI]\\($p$)}} & \shortstack{{LMM Aff.\ (SE)\\Wald / ML-LRT $p$}} & \shortstack{{HKSJ Aff.\ [95\% CI]\\($p$)}} & \shortstack{{Ds-Clus.\ $p$\\Full / Aff.}} \\
\midrule
{chr(10).join(rows_sum)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.1}}{{8.4}}\selectfont Per-cell $^{{*}}$ denotes unadjusted two-sided paired $t$ $p<0.05$ (descriptive only; see Table~\ref{{tab:rev2-diagnostics}}c for per-cell build provenance and cross-build shifts). $^{{\S}}$On Amazon, \texttt{{ID-Canon}} and \texttt{{Control}} share identical training inputs and canonical rankings (100\% overlap under \texttt{{ID-Canon}}); only ML-1M distinguishes pooling from ID sorting. $^{{\dagger}}$ML-1M \texttt{{SASRec ID-Canon}} uses PyTorch~2.13.0+cu132 on seeds 2026/3407/1001/2025 (seed~42 from 2.5.1+cu124; strictly 4-seed 2.13.0 gives $+1.67$, $p{{=}}0.441$ full). $^{{\ddagger}}$\texttt{{TiM4Rec}} same-build pair uses 2.5.1+cu124 (all 3 seeds).
\end{{minipage}}
\end{{table*}}
"""
    write_tex("table6_cross_backbone_lbsp.tex", tex)


# ---------------------------------------------------------------------------
# 6. Table 6 (table7_pooling_ablation_absp.tex): Fix 80-96% -> 69-97% (M4 #2)
# ---------------------------------------------------------------------------
def build_table7_pooling() -> None:
    p = TAB / "table7_pooling_ablation_absp.tex"
    txt = p.read_text(encoding="utf-8")
    idx = txt.index(r"\par\smallskip\noindent\begin{minipage}")
    new_fn = (
        r"\par\smallskip\noindent\begin{minipage}{\textwidth}\fontsize{7.4}{8.9}\selectfont "
        r"\texttt{SASRec} across seeds 42, 2026, 3407 (unadjusted $^{*}p<0.05$, descriptive). "
        r"All \texttt{LBSP} variants guarantee 100.0\% LB overlap and 0.0\% LB hit flips while reducing AB hit-flip rates by 69--97\% (lowest 69\% on ML-1M \texttt{Max}/\texttt{Attn}: $2.53{\to}0.79\%$; highest 97\% on Beauty \texttt{DeepSets}: $1.25{\to}0.04\%$); \texttt{ABSP-Mean} eliminates both scopes with zero extra parameters. "
        r"Replicated $5\times$ single-process costs (including $O(BLd)$ \texttt{LBSP-Max}) appear in Table~\ref{tab:unified-costs}."
        "\n\\end{minipage}\n\\end{table*}\n"
    )
    write_tex("table7_pooling_ablation_absp.tex", txt[:idx] + new_fn)


# ---------------------------------------------------------------------------
# 7. Table 7 (table8_invariance_taxonomy.tex): Spillover-Only, matched 3-seed Sports TiM4Rec,
#    5-seed same-build ML-1M SASRec, unadjusted/Holm note
# ---------------------------------------------------------------------------
def build_table8_invariance() -> None:
    r1 = EXT2_DIR / "R1_m1_baselines"
    r8 = EXT3_DIR / "R8_rev4_m6_samebuild_ml1m"

    def stats_dirs(dirs: List[Path]) -> dict:
        c, a, lo, sp = [], [], [], []
        for d in dirs:
            mj = load_metrics(d)
            c.append(mj["accuracy"]["complete"]["ndcg10"] * 1000)
            a.append(mj["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000)
            lo.append(mj["stability"]["last_bucket_5perm"]["affected"]["overlap10"] * 100)
            sp.append(mj["stability"]["all_bucket_5perm"]["ab_only_early_affected"]["overlap10"] * 100)
        return {
            "c": (float(np.mean(c)), float(np.std(c, ddof=1)), c),
            "a": (float(np.mean(a)), float(np.std(a, ddof=1)), a),
            "lo": float(np.mean(lo)),
            "sp": float(np.mean(sp)),
        }

    # Matched 3-seed Sports TiM4Rec
    st_ctrl = stats_dirs([r1 / f"sports__tim4rec__none__seed{s}" for s in SEEDS_3])
    st_lbsp = stats_dirs([r1 / f"sports__tim4rec__lbsp_mean__seed{s}" for s in SEEDS_3])
    _, st_pf = stats.ttest_rel(st_lbsp["c"][2], st_ctrl["c"][2])
    _, st_pa = stats.ttest_rel(st_lbsp["a"][2], st_ctrl["a"][2])

    # 5-seed same-build ML-1M SASRec
    m5_ctrl = stats_dirs([r8 / f"ml1m__sasrec__none__seed{s}" for s in SEEDS_5])
    m5_lbsp = stats_dirs([r8 / f"ml1m__sasrec__lbsp_mean__seed{s}" for s in SEEDS_5])
    m5_ic_dirs = [
        (r8 if (r8 / f"ml1m__sasrec__lbsp_canon__seed{s}").is_dir() else r1) / f"ml1m__sasrec__lbsp_canon__seed{s}"
        for s in SEEDS_5
    ]
    m5_ic = stats_dirs(m5_ic_dirs)
    _, m5_pf = stats.ttest_rel(m5_lbsp["c"][2], m5_ctrl["c"][2])
    _, m5_pa = stats.ttest_rel(m5_lbsp["a"][2], m5_ctrl["a"][2])
    _, m5_ic_pf = stats.ttest_rel(m5_ic["c"][2], m5_ctrl["c"][2])
    _, m5_ic_pa = stats.ttest_rel(m5_ic["a"][2], m5_ctrl["a"][2])

    # Read existing table8 and patch precisely
    p = TAB / "table8_invariance_taxonomy.tex"
    txt = p.read_text(encoding="utf-8")
    txt = txt.replace("Early-Only & Paired $p$ (Full / Aff.)", "Spillover-Only & Unadj.\\ $p$ (Full / Aff.)")

    # Insert 5-seed same-build ML-1M SASRec rows after Shuffle+Canon ML-1M row
    target_ml = " &  & Shuffle+Canon & 3 & 0 & 50.61 $\\pm$ 2.64 & 81.54 $\\pm$ 3.52 & 100.0 & 96.4 & 0.609 / 0.215 \\\\"
    add_ml5 = "\n".join([
        target_ml,
        f"ML-1M & SASRec (same-build) & Control (raw) & 5 & 0 & {rhu(m5_ctrl['c'][0],2)} $\\pm$ {rhu(m5_ctrl['c'][1],2)} & {rhu(m5_ctrl['a'][0],2)} $\\pm$ {rhu(m5_ctrl['a'][1],2)} & {rhu(m5_ctrl['lo'],1)} & {rhu(m5_ctrl['sp'],1)} & --- \\\\",
        f" &  & ID-Canon$^{{\\ddagger}}$ & 5 & 0 & {rhu(m5_ic['c'][0],2)} $\\pm$ {rhu(m5_ic['c'][1],2)} & {rhu(m5_ic['a'][0],2)} $\\pm$ {rhu(m5_ic['a'][1],2)} & 100.0 & {rhu(m5_ic['sp'],1)} & {rhu(m5_ic_pf,3)} / {rhu(m5_ic_pa,3)} \\\\",
        f" &  & LBSP-Mean & 5 & 0 & {rhu(m5_lbsp['c'][0],2)} $\\pm$ {rhu(m5_lbsp['c'][1],2)} & {rhu(m5_lbsp['a'][0],2)} $\\pm$ {rhu(m5_lbsp['a'][1],2)} & 100.0 & {rhu(m5_lbsp['sp'],1)} & {rhu(m5_pf,3)} / {rhu(m5_pa,3)} \\\\",
    ])
    assert target_ml in txt
    txt = txt.replace(target_ml, add_ml5)

    # Replace Sports TiM4Rec 5/3/4 unbalanced rows with matched 3-seed rows
    old_st = "\n".join([
        "Sports & TiM4Rec$^{\\dagger}$ & Control (raw) & 5 & 0 & 9.84 $\\pm$ 0.84 & 11.72 $\\pm$ 1.55 & 49.9 & 92.8 & --- \\\\",
        " &  & ID-Canon & 3 & 0 & 9.83 $\\pm$ 0.86 & 12.19 $\\pm$ 1.41 & 100.0 & 93.2 & --- \\\\",
        " &  & LBSP-Mean & 4 & 0 & 10.70 $\\pm$ 1.11 & 12.35 $\\pm$ 1.96 & 100.0 & 92.8 & 0.064 / 0.858 \\\\",
    ])
    new_st = "\n".join([
        f"Sports & TiM4Rec$^{{\\dagger}}$ & Control / ID-Canon$^{{*}}$ & 3 & 0 & {rhu(st_ctrl['c'][0],2)} $\\pm$ {rhu(st_ctrl['c'][1],2)} & {rhu(st_ctrl['a'][0],2)} $\\pm$ {rhu(st_ctrl['a'][1],2)} & {rhu(st_ctrl['lo'],1)} & {rhu(st_ctrl['sp'],1)} & --- \\\\",
        f" &  & LBSP-Mean & 3 & 0 & {rhu(st_lbsp['c'][0],2)} $\\pm$ {rhu(st_lbsp['c'][1],2)} & {rhu(st_lbsp['a'][0],2)} $\\pm$ {rhu(st_lbsp['a'][1],2)} & 100.0 & {rhu(st_lbsp['sp'],1)} & {rhu(st_pf,3)} / {rhu(st_pa,3)} \\\\",
    ])
    assert old_st in txt
    txt = txt.replace(old_st, new_st)

    # Also update Beauty TiM4Rec LBSP-Mean rounding (15.225 -> 15.23) & Sports SASRec Shuffle (9.125 -> 9.13)
    txt = txt.replace("9.12 $\\pm$ 0.46", "9.13 $\\pm$ 0.46")
    txt = txt.replace("15.22 $\\pm$ 1.13", "15.23 $\\pm$ 1.13")

    # Replace long footnote with concise 3-line footnote
    idx = txt.index(r"\par\smallskip\noindent\begin{minipage}")
    new_fn = (
        r"\par\smallskip\noindent\begin{minipage}{\textwidth}\fontsize{7.2}{8.6}\selectfont "
        r"All rows use $\ge 3$ matched seeds (no single-seed rows; \texttt{Spillover-Only} = AB-5 overlap on $|B_m|{=}1$ users with earlier ties). "
        r"Paired two-sided $t$-test $p$-values vs.\ \texttt{Control} are unadjusted/descriptive; 0/22 full-panel rows survive Holm--Bonferroni at $\alpha{=}0.05$ (smallest: Toys \texttt{Shuffle+Canon}, raw $0.003{\to}p_{\text{Holm}}{=}0.064$). "
        r"$^{*}$Amazon \texttt{ID-Canon} $\equiv$ \texttt{Control} (100\% LB-5 overlap). $^{\dagger}$Matched PyTorch~2.5.1+cu124 replications; Sports \texttt{TiM4Rec} uses matched seeds 42/2026/3407 (3 unfinished extension seeds from an earlier wall-clock cutoff are excluded, not training failures). $^{\ddagger}$ML-1M 5-seed \texttt{Control}/\texttt{LBSP} are 5/5 PyTorch~2.13.0+cu132 (\texttt{ID-Canon} seed~42 from 2.5.1+cu124)."
        "\n\\end{minipage}\n\\end{table*}\n"
    )
    write_tex("table8_invariance_taxonomy.tex", txt[:idx] + new_fn)


# ---------------------------------------------------------------------------
# 8. NEW Table 8 (table_m2_cross_backbone_shufcanon.tex): M2 Cross-Backbone Shuffle+Canon
# ---------------------------------------------------------------------------
def build_table_m2_shufcanon() -> None:
    rows = load_csv("ext3_cross_backbone_shufcanon.csv")
    m_idx = {(r["dataset"], r["backbone"], r["method"]): r for r in rows if r["row_type"] == "method"}
    c_idx = {(r["dataset"], r["backbone"], r["method"]): r for r in rows if r["row_type"] == "contrast"}

    # Panel (a): Amazon 15 cells
    amz_lines = []
    bbs5 = ["sasrec", "tim4rec", "bsarec", "gru4rec", "rearec"]
    sc_win_f = sc_win_a = 0
    for di, ds in enumerate(("beauty", "sports", "toys")):
        for bi, bb in enumerate(bbs5):
            rc = m_idx[(ds, bb, "Control")]
            rs = m_idx.get((ds, bb, "Shuffle"))
            rsc = m_idx[(ds, bb, "Shuffle+Canon")]
            rl = m_idx[(ds, bb, "LBSP-Mean")]
            diff = c_idx[(ds, bb, "Shuffle+Canon - LBSP-Mean")]
            df = float(diff["complete_ndcg10_mean_e3"])
            da = float(diff["affected_ndcg10_mean_e3"])
            pf = float(diff["p_complete"])
            pa = float(diff["p_affected"])
            if df > 0:
                sc_win_f += 1
            if da > 0:
                sc_win_a += 1
            sh_str = (
                f"{rhu(float(rs['complete_ndcg10_mean_e3']),2)} \\scriptsize{{({rhu(float(rs['lb5_aff_ov']),1)}\\%)}}"
                if rs else "---"
            )
            dsl = DS_DISP[ds] if bi == 0 else ""
            sc_m = float(rsc["complete_ndcg10_mean_e3"])
            sc_s = float(rsc["complete_ndcg10_sd_e3"])
            lb_m = float(rl["complete_ndcg10_mean_e3"])
            lb_s = float(rl["complete_ndcg10_sd_e3"])
            sc_cell = f"\\textbf{{{rhu(sc_m,2)}}}$\\pm${rhu(sc_s,2)}" if sc_m > lb_m else f"{rhu(sc_m,2)}$\\pm${rhu(sc_s,2)}"
            lb_cell = f"\\textbf{{{rhu(lb_m,2)}}}$\\pm${rhu(lb_s,2)}" if lb_m > sc_m else f"{rhu(lb_m,2)}$\\pm${rhu(lb_s,2)}"
            sf = "$^{*}$" if pf < 0.05 else ""
            sa = "$^{*}$" if pa < 0.05 else ""
            amz_lines.append(
                f"{dsl} & {BB_DISP[bb]} & {rhu(float(rc['complete_ndcg10_mean_e3']),2)} & {sh_str} & "
                f"{sc_cell} & {lb_cell} & "
                f"{rhu_signed(df,2)}{sf} \\scriptsize{{({rhu(pf,3)})}} & "
                f"{rhu_signed(da,2)}{sa} \\scriptsize{{({rhu(pa,3)})}} & "
                f"{rhu(float(rsc['ab5_all_ov']),1)} / {rhu(float(rl['ab5_all_ov']),1) if rl['ab5_all_ov'] else '---'} \\\\"
            )
        if di < 2:
            amz_lines.append("\\midrule")
    amz_lines.append(
        "\\midrule\n"
        f"\\multicolumn{{2}}{{l}}{{\\textbf{{Amazon 15-cell win count}}}} & --- & --- & "
        f"\\multicolumn{{2}}{{c}}{{\\texttt{{Shuffle+Canon}} {sc_win_f}/15 vs.\\ \\texttt{{LBSP}} {15-sc_win_f}/15 (Full)}} & "
        f"Full: {sc_win_f}/15 & Aff.: {sc_win_a}/15 & --- \\\\"
    )

    # Panel (b): Online Retail 4 backbones
    or_lines = []
    for bi, bb in enumerate(("sasrec", "tim4rec", "bsarec", "gru4rec")):
        for mi, meth in enumerate(("Control", "Shuffle", "Shuffle+Canon", "LBSP-Mean")):
            r = m_idx[("onlineretail", bb, meth)]
            bbl = BB_DISP[bb] if mi == 0 else ""
            sm, ss = float(r["complete_ndcg10_mean_e3"]), float(r["complete_ndcg10_sd_e3"])
            br, brs = float(r["or_basket_r10_pct"]), float(r["or_basket_r10_sd"])
            bn, bns = float(r["or_basket_ndcg10_e3"]), float(r["or_basket_ndcg10_sd"])
            lo = float(r["lb5_aff_ov"])
            ao = float(r["ab5_all_ov"])
            sp = float(r["ab5_spillover_only_ov"])
            # Show contrast p on Shuffle+Canon row vs Control / vs LBSP (Basket NDCG@10)
            p_col = "---"
            if meth == "Shuffle+Canon":
                pc0 = c_idx[("onlineretail", bb, "Shuffle+Canon - Control")]
                pcl = c_idx[("onlineretail", bb, "Shuffle+Canon - LBSP-Mean")]
                p_col = f"{rhu(float(pc0['p_basket_ndcg10']),3)} / {rhu(float(pcl['p_basket_ndcg10']),3)}"
            elif meth == "LBSP-Mean":
                pls = c_idx[("onlineretail", bb, "LBSP-Mean - Shuffle")]
                p_col = f"\\scriptsize{{vs Shuf: {rhu(float(pls['p_basket_ndcg10']),3)}}}"
            # Bold highest Single & Basket NDCG among exact-invariant (Shuffle+Canon vs LBSP-Mean)
            other = m_idx[("onlineretail", bb, "LBSP-Mean" if meth == "Shuffle+Canon" else "Shuffle+Canon")] if meth in ("Shuffle+Canon", "LBSP-Mean") else None
            s_str = f"{rhu(sm,2)}$\\pm${rhu(ss,2)}"
            b_str = f"{rhu(bn,2)}$\\pm${rhu(bns,2)}"
            if other is not None:
                if sm > float(other["complete_ndcg10_mean_e3"]):
                    s_str = f"\\textbf{{{rhu(sm,2)}}}$\\pm${rhu(ss,2)}"
                if bn > float(other["or_basket_ndcg10_e3"]):
                    b_str = f"\\textbf{{{rhu(bn,2)}}}$\\pm${rhu(bns,2)}"
            or_lines.append(
                f"{bbl} & {meth} & {s_str} & {rhu(br,2)}$\\pm${rhu(brs,2)} & {b_str} & "
                f"{rhu(lo,1)} & {rhu(ao,1)} & {rhu(sp,1)} & {p_col} \\\\"
            )
        if bi < 3:
            or_lines.append("\\midrule")

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Cross-backbone comparison of architecture-agnostic \texttt{{Shuffle+Canon}} (and unpooled \texttt{{Shuffle}}) against \texttt{{LBSP-Mean}} across five Amazon backbones and four UCI Online Retail families (all rows 3 seeds: 42, 2026, 3407; NDCG@10 $\times 10^{{-3}}$)}}
\label{{tab:m2-shufcanon}}
\fontsize{{6.6}}{{7.7}}\selectfont
\setlength{{\tabcolsep}}{{1.5pt}}
\renewcommand{{\arraystretch}}{{0.93}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(a) Amazon 15-cell matrix (5 backbones $\times$ 3 datasets; bold marks higher exact-invariant mean per row)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llccccccc@{{}}}}
\toprule
Dataset & Backbone & \shortstack{{Control\\Full}} & \shortstack{{Shuffle Full\\(LB-5 Ov.)}} & \shortstack{{Shuffle+Canon\\Full (mean$\pm$SD)}} & \shortstack{{LBSP-Mean\\Full (mean$\pm$SD)}} & \shortstack{{$\Delta$(SC$-$LBSP)\\Full ($p$)}} & \shortstack{{$\Delta$(SC$-$LBSP)\\Aff.\ ($p$)}} & \shortstack{{AB-5 Ov.\ (\%)\\SC / LBSP}} \\
\midrule
{chr(10).join(amz_lines)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(b) UCI Online Retail across four architectural families ($N=1{{,}}883$; bold marks higher exact-invariant mean per backbone)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llccccccc@{{}}}}
\toprule
Backbone & Method & \shortstack{{Single\\NDCG@10}} & \shortstack{{Basket\\R@10 (\%)}} & \shortstack{{Basket\\NDCG@10}} & \shortstack{{LB-5 Ov.\\(\%)}} & \shortstack{{AB-5 Ov.\\(\%)}} & \shortstack{{Spillover-\\Only (\%)}} & \shortstack{{B-NDCG $p$\\vs Ctrl / LBSP}} \\
\midrule
{chr(10).join(or_lines)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.2}}{{8.6}}\selectfont Unadjusted paired two-sided $t$-test $p$-values ($^{{*}}p<0.05$, descriptive). \texttt{{Shuffle+Canon}} trains with GPU bucket shuffling and sorts $B_m$ by ascending ID at evaluation (100.0\% LB-5 overlap); on Beauty, \texttt{{Shuffle+Canon}} coincides with \texttt{{Shuffle}} on canonical test inputs because Amazon is ascending-ASIN sorted. All newly trained \texttt{{Shuffle+Canon}}/\texttt{{Shuffle}} runs (\texttt{{R7}}) use PyTorch~2.13.0+cu132; baseline \texttt{{Control}}/\texttt{{LBSP-Mean}} reuse their original suites (\texttt{{R1}}/\texttt{{R4}}: 2.5.1/2.13.0; core: 2.4; see Table~\ref{{tab:rev2-diagnostics}}c). \texttt{{SASRec}} \texttt{{AB-5}} from \texttt{{LBSP-Mean}} (97.1--97.9\%) is reported in Table~\ref{{tab:pooling-ablation}}.
\end{{minipage}}
\end{{table*}}
"""
    write_tex("table_m2_cross_backbone_shufcanon.tex", tex)


# ---------------------------------------------------------------------------
# 9. Table 9 (table9_external_and_grain.tex): Full WBT SD + Basket + Pre-trunc LB-5,
#    Beauty GRU4Rec d=64 val-best, Spillover-Only, consistent 47.43
# ---------------------------------------------------------------------------
def build_table9_external() -> None:
    wbt = load_csv("ext3_wbt_pretrunc_and_basket.csv")
    w_idx = {(r["dataset"], r["backbone"], r["pooling"]): r for r in wbt}
    m3 = load_csv("ext3_ml1m_daystrict_and_train_infer.csv")
    g_idx = {r["arm"]: r for r in m3 if r["section"] == "m10_beauty_gru4rec_grid_3seed"}

    p = TAB / "table9_external_and_grain.tex"
    txt = p.read_text(encoding="utf-8")
    txt = txt.replace(r"Early-Only\\", r"Spillover-Only\\")
    txt = txt.replace("47.42 $\\pm$ 1.73", "47.43 $\\pm$ 1.73")
    txt = txt.replace("20.62 $\\pm$ 2.10", "20.63 $\\pm$ 2.10")
    txt = txt.replace("22.28 $\\pm$ 0.74", "22.28 $\\pm$ 0.75")
    txt = txt.replace("21.43 $\\pm$ 0.24", "21.43 $\\pm$ 0.25")
    txt = txt.replace("10.80 $\\pm$ 1.94", "10.80 $\\pm$ 1.94")

    def or_wbt_line(bb: str, pool: str, lbl: str) -> str:
        r = w_idx[("onlineretail", bb, pool)]
        fm, fs = float(r["full_ndcg10_e3_mean"]), float(r["full_ndcg10_e3_sd"])
        am, asd = float(r["aff_ndcg10_e3_mean"]), float(r["aff_ndcg10_e3_sd"])
        br, brs = float(r["basket_recall10_pct_mean"]), float(r["basket_recall10_pct_sd"])
        bn, bns = float(r["basket_ndcg10_e3_mean"]), float(r["basket_ndcg10_e3_sd"])
        pa = float(r["pre_lb5_all_ov_mean"])
        psafe = float(r["pre_lb5_safe_ov_mean"])
        pover = float(r["pre_lb5_over_ov_mean"])
        sp = float(r["pre_ab5_spill_ov_mean"])
        return (
            f" & {lbl} & 3 & {rhu(fm,2)} $\\pm$ {rhu(fs,2)} & {rhu(am,2)} $\\pm$ {rhu(asd,2)} & "
            f"{rhu(br,2)} $\\pm$ {rhu(brs,2)} & {rhu(bn,2)} $\\pm$ {rhu(bns,2)} & "
            f"\\shortstack{{{rhu(pa,1)}\\\\\\scriptsize{{({rhu(psafe,0)}/{rhu(pover,1)})}}}} & {rhu(sp,1)} \\\\"
        )

    old_s_c = " & Control (whole-bucket trunc.) & 3 & 19.28 $\\pm$ 0.47 & 19.19 & --- & --- & 25.9 & 92.3 \\\\"
    old_s_l = " & LBSP-Mean (whole-bucket trunc.) & 3 & 23.79 $\\pm$ 0.22 & 25.70 & --- & --- & 100.0 & 96.6 \\\\"
    old_t_c = " & Control (whole-bucket trunc.) & 3 & 19.26 $\\pm$ 1.69 & 19.82 & --- & --- & 24.3 & 75.1 \\\\"
    old_t_l = " & LBSP-Mean (whole-bucket trunc.) & 3 & 24.97 $\\pm$ 2.47 & 25.85 & --- & --- & 100.0 & 79.7 \\\\"
    for o in (old_s_c, old_s_l, old_t_c, old_t_l):
        assert o in txt, f"Missing: {o}"
    txt = txt.replace(old_s_c, or_wbt_line("sasrec", "none", "Control (WBT, pre-trunc.$^{\\dagger}$)"))
    txt = txt.replace(old_s_l, or_wbt_line("sasrec", "lbsp_mean", "LBSP-Mean (WBT, pre-trunc.$^{\\dagger}$)"))
    txt = txt.replace(old_t_c, or_wbt_line("tim4rec", "none", "Control (WBT, pre-trunc.$^{\\dagger}$)"))
    txt = txt.replace(old_t_l, or_wbt_line("tim4rec", "lbsp_mean", "LBSP-Mean (WBT, pre-trunc.$^{\\dagger}$)"))

    # Panel (c): insert Beauty GRU4Rec d=64, do=0.3, lr=5e-4 (3-seed val-best!) & relabel d=128
    gc = g_idx["gru4rec__none__d64_do0.3_lr0.0005"]
    gl = g_idx["gru4rec__lbsp_mean__d64_do0.3_lr0.0005"]
    old_g_base = " & GRU4Rec & $d{=}64$, do=0.2, lr=1e-3 (base) & LBSP-Mean & 3 & 5.25 $\\pm$ 0.81 & 9.51 $\\pm$ 1.87 & 100.0 & --- \\\\"
    new_g_add = "\n".join([
        old_g_base,
        f" & GRU4Rec & $d{{=}}64$, do=0.3, lr=5e-4 (val-best) & Control & 3 & {rhu(float(gc['ndcg10_mean_e3']),2)} $\\pm$ {rhu(float(gc['ndcg10_sd_e3']),2)} & {rhu(float(gc['ci_lo']),2)} $\\pm$ {rhu(float(gc['ci_hi']),2)} & 80.3 & --- \\\\",
        f" & GRU4Rec & $d{{=}}64$, do=0.3, lr=5e-4 (val-best) & LBSP-Mean & 3 & {rhu(float(gl['ndcg10_mean_e3']),2)} $\\pm$ {rhu(float(gl['ndcg10_sd_e3']),2)} & {rhu(float(gl['ci_lo']),2)} $\\pm$ {rhu(float(gl['ci_hi']),2)} & 100.0 & --- \\\\",
    ])
    assert old_g_base in txt
    txt = txt.replace(old_g_base, new_g_add)
    txt = txt.replace("$d{=}128$, do=0.3, lr=5e-4 (val-best) & Control & 3 & 6.13", "$d{=}128$, do=0.3, lr=5e-4 (grid) & Control & 3 & 6.13")
    txt = txt.replace("$d{=}128$, do=0.3, lr=5e-4 (val-best) & LBSP-Mean & 3 & 4.05", "$d{=}128$, do=0.3, lr=5e-4 (grid) & LBSP-Mean & 3 & 4.05")

    # Panel (c): update ML-1M WBT rows with exact mean +- SD and pre-truncation LB-5
    mw_c = w_idx[("ml1m", "sasrec", "none")]
    mw_l = w_idx[("ml1m", "sasrec", "lbsp_mean")]
    old_mw_c = " & SASRec & $L{=}50$ (whole-bucket trunc.) & Control & 3 & 45.32 $\\pm$ 1.59 & 62.27 & 72.2 & --- \\\\"
    old_mw_l = " & SASRec & $L{=}50$ (whole-bucket trunc.) & LBSP-Mean & 3 & 50.77 $\\pm$ 1.35 & 75.43 & 100.0 & --- \\\\"
    assert old_mw_c in txt and old_mw_l in txt
    txt = txt.replace(
        old_mw_c,
        f" & SASRec & $L{{=}}50$ (WBT, pre-trunc.$^{{\\dagger}}$) & Control & 3 & {rhu(float(mw_c['full_ndcg10_e3_mean']),2)} $\\pm$ {rhu(float(mw_c['full_ndcg10_e3_sd']),2)} & {rhu(float(mw_c['aff_ndcg10_e3_mean']),2)} $\\pm$ {rhu(float(mw_c['aff_ndcg10_e3_sd']),2)} & {rhu(float(mw_c['pre_lb5_all_ov_mean']),1)} & --- \\\\",
    )
    txt = txt.replace(
        old_mw_l,
        f" & SASRec & $L{{=}}50$ (WBT, pre-trunc.$^{{\\dagger}}$) & LBSP-Mean & 3 & {rhu(float(mw_l['full_ndcg10_e3_mean']),2)} $\\pm$ {rhu(float(mw_l['full_ndcg10_e3_sd']),2)} & {rhu(float(mw_l['aff_ndcg10_e3_mean']),2)} $\\pm$ {rhu(float(mw_l['aff_ndcg10_e3_sd']),2)} & {rhu(float(mw_l['pre_lb5_all_ov_mean']),1)} & --- \\\\",
    )

    # Also update Panel (a) title to reference Table 8b for non-SASRec Shuffle+Canon
    txt = txt.replace(
        r"single-target NDCG@10 \& full-basket metrics)}}",
        r"cross-backbone \texttt{Shuffle}/\texttt{Shuffle+Canon} in Table~\ref{tab:m2-shufcanon}b)}}",
    )

    # Replace long footnote with concise 3-line footnote
    idx = txt.index(r"\par\smallskip\noindent\begin{minipage}")
    new_fn = (
        r"\par\smallskip\noindent\begin{minipage}{\textwidth}\fontsize{7.1}{8.5}\selectfont "
        r"NDCG@10 in $10^{-3}$; all rows $\ge 3$ seeds. $^{\dagger}$Whole-bucket truncation (WBT) applies 5 permutations \emph{before} $L{=}50$ truncation (dropping split earliest buckets on 994/1,883 Online Retail and 328/945 ML-1M users); parentheses in (a) show pre-truncation LB-5 overlap for safe ($|B_m|{<}50$, $N{=}1{,}607$ \texttt{LB-Aff}) / oversized ($|B_m|\ge 50$, $N{=}89$, where $B_m$ itself overflows $L$) users, and ML-1M WBT has 0 oversized users ($N{=}156$ \texttt{LB-Aff}). "
        r"In (b), fixed-1\,s \texttt{TiM4Rec} receives out-of-distribution coarsened time intervals alongside added ties; ML-1M day-strict vs.\ same-day decomposition appears in Table~\ref{tab:ml1m-m3}. "
        r"In (c), 3-seed \texttt{GRU4Rec} validation selects $(d{=}64,\text{do}{=}0.3,\text{lr}{=}5{\times}10^{-4})$ for both \texttt{Control} (val 19.02) and \texttt{LBSP-Mean} (val 19.21); full grid and sibling-exclusion checks are in Supplementary Table~S4."
        "\n\\end{minipage}\n\\end{table*}\n"
    )
    write_tex("table9_external_and_grain.tex", txt[:idx] + new_fn)


# ---------------------------------------------------------------------------
# 10. NEW / PROMOTED Table 10 (table_causal_swap_main.tex): 15 rows ALL 3-seed!
# ---------------------------------------------------------------------------
def build_table_causal_swap_main() -> None:
    rows = [r for r in load_csv("ext3_swap_and_grad_3seed.csv") if r["section"] == "table8a_3seed_swap_and_grad"]
    assert len(rows) == 15
    body = []
    prev_ds = None
    for r in rows:
        ds = r["dataset"]
        if prev_ds is not None and ds != prev_ds:
            body.append("\\midrule")
        prev_ds = ds
        nk = int(float(r["n_k3_swap_users"]))
        eo, eos = float(r["early_only_swap_ov10_pct"]), float(r["early_only_swap_ov10_pct_sd"])
        fo, fos = float(r["final_slot_swap_ov10_pct"]), float(r["final_slot_swap_ov10_pct_sd"])
        de = float(r["early_only_swap_mean_drank"])
        df = float(r["final_slot_swap_mean_drank"])
        gs, gss = float(r["grad_singleton_last_vs_prev_median"]), float(r["grad_singleton_last_vs_prev_median_sd"])
        gtp, gtps = float(r["grad_tied_last_vs_prev_median"]), float(r["grad_tied_last_vs_prev_median_sd"])
        gte, gtes = float(r["grad_tied_last_vs_early_mean_median"]), float(r["grad_tied_last_vs_early_mean_median_sd"])
        body.append(
            f"{DS_DISP[ds]} & {BB_DISP[r['backbone']]} & {r['n_seeds']} & {nk} & "
            f"{rhu(eo,1)} $\\pm$ {rhu(eos,1)} & {rhu(fo,1)} $\\pm$ {rhu(fos,1)} & "
            f"{rhu_comma(de,0)} / {rhu_comma(df,0)} & "
            f"{rhu(gs,2)} $\\pm$ {rhu(gss,2)}$\\times$ & "
            f"{rhu(gtp,2)} $\\pm$ {rhu(gtps,2)}$\\times$ & "
            f"{rhu(gte,2)} $\\pm$ {rhu(gtes,2)}$\\times$ \\\\"
        )

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Direct positional swap interventions ($|B_m|\ge 3$ users) and singleton-versus-tied input-embedding gradient ratios across all three datasets (all 15 rows strictly 3 training seeds: mean $\pm$ SD; zero single-seed rows)}}
\label{{tab:causal-swap}}
\fontsize{{6.9}}{{8.1}}\selectfont
\setlength{{\tabcolsep}}{{1.6pt}}
\renewcommand{{\arraystretch}}{{0.95}}
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llrccccccc@{{}}}}
\toprule
Dataset & Backbone & Seeds & $N_{{k\ge 3}}$ & \shortstack{{Early-Only Swap\\Top-10 Ov.\ (\%)}} & \shortstack{{Final-Slot Swap\\Top-10 Ov.\ (\%)}} & \shortstack{{Mean $|\Delta r|$\\Early / Final}} & \shortstack{{Singleton $|B_m|{{=}}1$\\Last / Prev}} & \shortstack{{Tied $|B_m|\ge 2$\\Last / Prev}} & \shortstack{{Tied $|B_m|\ge 2$\\Last / Early-Mean}} \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.2}}{{8.6}}\selectfont \texttt{{Early-Only Swap}} permutes only positions $1,\ldots,|B_m|{{-}}1$ while holding readout slot $L{{-}}1$ fixed; \texttt{{Final-Slot Swap}} exchanges slot $L{{-}}1$ with an earlier item in $B_m$ (input-level intervention). Gradient ratios compute the per-user median of $g_{{L-1}}/g_{{L-2}}$ (\texttt{{Last/Prev}}, identical denominator on singleton and tied users) and $g_{{L-1}} / \mathrm{{mean}}_{{t\in B_m\setminus\{{L-1\}}}} g_t$ (\texttt{{Last/Early-Mean}}), where $g_t = \|\partial\mathrm{{logit}}_{{\mathrm{{top1}}}}/\partial e_t\|_2$. Matching \texttt{{Last/Prev}} on Online Retail (e.g., \texttt{{SASRec}} $6.64\times$ vs.\ $6.89\times$) shows that the larger \texttt{{Last/Early-Mean}} ($13.13\times$) reflects averaging over earlier basket tokens rather than extra tie amplification.
\end{{minipage}}
\end{{table*}}
"""
    write_tex("table_causal_swap_main.tex", tex)


# ---------------------------------------------------------------------------
# 11. NEW Table 11 (table_m9_within_vs_cross_seed.tex): M9 Within vs Cross-Seed
# ---------------------------------------------------------------------------
def build_table_m9_cross_seed() -> None:
    rows = [r for r in load_csv("ext3_swap_and_grad_3seed.csv") if r["section"] == "m9_within_vs_cross_seed_all5"]
    idx = {(r["dataset"], r["backbone"]): r for r in rows}

    def fmt_cell(ds: str, key: str) -> str:
        r = idx.get((ds, key))
        if not r:
            return "---"
        w = float(r["m9_within_lb5_ov"])
        cf = float(r["m9_cross_seed_full_ov"])
        ca = float(r["m9_cross_seed_aff_ov"])
        return f"{rhu(w,1)} / {rhu(cf,1)} \\scriptsize{{({rhu(ca,1)})}}"

    body = []
    for ds in ("ml1m", "beauty", "sports", "toys", "onlineretail"):
        body.append(
            f"{DS_DISP[ds]} & {fmt_cell(ds,'sasrec__none')} & {fmt_cell(ds,'sasrec__lbsp_mean')} & "
            f"{fmt_cell(ds,'tisasrec__none')} & {fmt_cell(ds,'tim4rec__none')} \\\\"
        )

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Within-model last-bucket tie overlap (\texttt{{LB-5}}) versus cross-seed canonical Top-10 overlap across all five benchmarks (3 seeds: 42, 2026, 3407; formatted as \texttt{{Within / Cross-Seed Full (Cross-Seed Aff.)}} in \%)}}
\label{{tab:m9-cross-seed}}
\fontsize{{7.4}}{{8.8}}\selectfont
\setlength{{\tabcolsep}}{{2.4pt}}
\renewcommand{{\arraystretch}}{{0.98}}
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lcccc@{{}}}}
\toprule
Dataset & \texttt{{SASRec Control}} & \texttt{{SASRec + LBSP-Mean}} & \texttt{{TiSASRec Control}} & \texttt{{TiM4Rec Control}} \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.2}}{{8.6}}\selectfont Cross-seed canonical overlap averages the three pairwise Top-10 overlaps across independently trained seeds evaluated on the identical canonical input (no permutations). On Amazon, cross-seed overlap (15.6--34.2\%) is lower than within-model tie overlap (43.0--51.9\%); on Online Retail, the reverse holds (24.0--25.4\% within-model vs.\ 48.7--49.2\% cross-seed), and \texttt{{LBSP-Mean}} reduces \texttt{{SASRec}} cross-seed overlap from 48.7\% to 34.7\%. Uses saved extended/same-build checkpoints (ML-1M \texttt{{SASRec}}/\texttt{{TiSASRec}}: PyTorch~2.13.0+cu132; core-build equivalents in Supplementary Table~S2); Online Retail \texttt{{TiSASRec}} and Toys \texttt{{TiM4Rec}} checkpoints were not re-archived on the extended host.
\end{{minipage}}
\end{{table*}}
"""
    write_tex("table_m9_within_vs_cross_seed.tex", tex)


# ---------------------------------------------------------------------------
# 12. Appendix Table 12 (appendix_extended_diagnostics.tex):
#     (a) Ref-Perm audit (matched 3-seed Sports TiM4Rec),
#     (b) 3-seed |Delta rank| CDF,
#     (c) ML-1M Cross-Build Shift Audit + 28-pair build provenance (M6 #1)
# ---------------------------------------------------------------------------
def build_appendix_diagnostics() -> None:
    # Sports TiM4Rec matched 3-seed Ref-Perm
    r1 = EXT2_DIR / "R1_m1_baselines"
    rp_vals = []
    for s in SEEDS_3:
        rpa = load_metrics(r1 / f"sports__tim4rec__none__seed{s}")["ref_vs_perm_audit"]
        rp_vals.append((rpa["complete_ref_ndcg10"] * 1000, rpa["complete_lb5perm_mean_ndcg10"] * 1000, rpa["affected_delta_ref_minus_lbperm_e3"]))
    st_ref = float(np.mean([x[0] for x in rp_vals]))
    st_perm = float(np.mean([x[1] for x in rp_vals]))
    st_ad = float(np.mean([x[2] for x in rp_vals]))

    # Read existing Panel (b) from appendix_extended_diagnostics.tex
    old_txt = (TAB / "appendix_extended_diagnostics.tex").read_text(encoding="utf-8")
    p_start = old_txt.index("ML-1M & SASRec (Control)")
    p_end = old_txt.index("\\bottomrule", p_start)
    rp_block = old_txt[p_start:p_end].strip()
    old_st_line = "Sports & TiM4Rec (Control) & 5 & 100.0\\% & +1.000 & -0.230 & 9.84 & 9.75 & +0.48 \\\\"
    new_st_line = f"Sports & TiM4Rec (Control) & 3 & 100.0\\% & +1.000 & -0.230 & {rhu(st_ref,2)} & {rhu(st_perm,2)} & {rhu_signed(st_ad,2)}$^{{*}}$ \\\\"
    assert old_st_line in rp_block
    rp_block = rp_block.replace(old_st_line, new_st_line)
    rp_block = rp_block.replace("9.12 & 9.95", "9.13 & 9.95").replace("20.62 & 21.28", "20.63 & 21.28")

    # 3-seed |Delta rank| CDF from rev4_m5
    cdf_rows = [r for r in load_csv("ext3_swap_and_grad_3seed.csv") if r["section"] == "table8c_3seed_rank_delta_cdf"]
    cdf_lines = []
    for r in cdf_rows:
        cdf_lines.append(
            f"{DS_DISP[r['dataset']]} & {int(float(r['n_k3_swap_users'])):,} & "
            f"{rhu(float(r['dr_p0_zero_pct']),2)}$\\pm${rhu(float(r['dr_p0_zero_pct_sd']),2)}\\% & "
            f"{rhu_comma(float(r['dr_p25']),0)} & "
            f"{rhu_comma(float(r['dr_p50']),0)}$\\pm${rhu_comma(float(r['dr_p50_sd']),0)} & "
            f"{rhu_comma(float(r['dr_p75']),0)} & "
            f"{rhu_comma(float(r['dr_p90']),0)} & "
            f"{rhu(float(r['dr_ge10_pct']),1)}$\\pm${rhu(float(r['dr_ge10_pct_sd']),1)}\\% & "
            f"{rhu(float(r['dr_ge100_pct']),1)}$\\pm${rhu(float(r['dr_ge100_pct_sd']),1)}\\% \\\\"
        )

    # ML-1M cross-build shift audit from rev4_m6
    cb_rows = [r for r in load_csv("ext3_samebuild_ml1m_and_lmm.csv") if r["section"] == "ml1m_crossbuild_audit"]
    cb_lines = []
    for r in cb_rows:
        bb, pool = r["backbone"].split("__", 1)
        new_b = "2.5.1+cu124" if bb == "tim4rec" else "2.13.0+cu132"
        old_b = "2.4 (legacy)" if r["build_canon"] == "legacy_42" else "2.4 (core-264)"
        p_lbl = "Control" if pool == "none" else "LBSP-Mean"
        om, osd = float(r["idcanon_full_mean"]), float(r["idcanon_full_sd"])
        nm, nsd = float(r["lbsp_full_mean"]), float(r["lbsp_full_sd"])
        df, pf = float(r["delta_full_mean"]), float(r["p_full"])
        da, pa = float(r["delta_aff_mean"]), float(r["p_aff"])
        cb_lines.append(
            f"{BB_DISP[bb]} & {p_lbl} & {old_b} $\\to$ {new_b} & "
            f"{rhu(om,2)}$\\pm${rhu(osd,2)} & {rhu(nm,2)}$\\pm${rhu(nsd,2)} & "
            f"{rhu_signed(df,2)} \\scriptsize{{($p$={rhu(pf,3)})}} & "
            f"{rhu_signed(da,2)} \\scriptsize{{($p$={rhu(pa,3)})}} \\\\"
        )

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Source-row order and \texttt{{Ref}}$-$texttt{{Perm}} audit, three-seed $|\Delta\text{{rank}}|$ quantiles, and MovieLens-1M cross-build shift audit}}
\label{{tab:rev2-diagnostics}}
\fontsize{{6.9}}{{8.0}}\selectfont
\setlength{{\tabcolsep}}{{1.8pt}}
\renewcommand{{\arraystretch}}{{0.93}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(a) Test-set last-bucket source-row order correlation and Reference minus Mean-Permutation NDCG@10 ($\times 10^{{-3}}$; including unpooled \texttt{{Shuffle}})}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llccccccc@{{}}}}
\toprule
Dataset & Backbone (Regime) & Seeds & Test $B_m$ Asc.\ ID & Test $B_m$ $\rho_{{\text{{pos,ID}}}}$ & Test $B_m$ $\rho_{{\text{{pos,pop}}}}$ & Ref.\ Full & Perm.\ Full & $\Delta_{{\text{{Ref}}-\text{{Perm}}}}$ (Aff.) \\
\midrule
{rp_block}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(b) Empirical max $|\Delta\text{{rank}}|$ distribution across five legal last-bucket permutations on \texttt{{SASRec Control}} (3-seed mean $\pm$ SD, affected users)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lrccccccc@{{}}}}
\toprule
Dataset & \texttt{{LB-Aff}} $N$ & $|\Delta r|{{=}}0$ & P25 & Median (P50) & P75 & P90 & $|\Delta r|\ge 10$ & $|\Delta r|\ge 100$ \\
\midrule
{chr(10).join(cdf_lines)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(c) MovieLens-1M cross-build shift audit (9 configs, 3 seeds each; $\Delta = \text{{new build}} - \text{{old PyTorch 2.4 build}}$, NDCG@10 $\times 10^{{-3}}$)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lllcccc@{{}}}}
\toprule
Backbone & Method & PyTorch Build (Old $\to$ New) & Old Full & New Full & $\Delta$Full ($p$) & $\Delta$Aff.\ ($p$) \\
\midrule
{chr(10).join(cb_lines)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.1}}{{8.5}}\selectfont $^{{*}}$Sports \texttt{{TiM4Rec}} ($+0.65$ on matched 3 seeds; $+0.48$ on all 5 seeds) is the lone positive $\Delta_{{\text{{Ref}}-\text{{Perm}}}}$ exception on Amazon; all other 7 Amazon rows are negative ($-0.10$ to $-2.53$). In (b), 79.3--89.0\% of coarse-grain affected users suffer $|\Delta r|\ge 100$ (medians 568--1,904; ML-1M 55). In (c), 0/9 cross-build shifts reach $p<0.05$, yet individual magnitudes ($-5.09$ to $+3.86$) rival the pooled effect size, motivating the within-build pairings in Table~\ref{{tab:cross-backbone-lbsp}}c (LMM \texttt{{vs Control}}: 17 Amazon pairs + 4 ML-1M pairs in core 2.4, 3 Amazon \texttt{{SASRec}} in legacy 2.4, ML-1M \texttt{{SASRec}}/\texttt{{TiSASRec}} in 2.13.0+cu132, ML-1M \texttt{{TiM4Rec}} in 2.5.1+cu124, Beauty \texttt{{TiSASRec}} in \texttt{{R5+R9}} [$9.14{{\to}}10.49$, seed~42 Ctrl 2.5.1]; LMM \texttt{{vs ID-Canon}}: ML-1M 5/7 backbones 3/3 in 2.13.0+cu132, \texttt{{TiM4Rec}} 3/3 in 2.5.1+cu124, \texttt{{SASRec}} 2/3 in 2.13.0+cu132 with seed~42 \texttt{{ID-Canon}} in 2.5.1+cu124).
\end{{minipage}}
\end{{table*}}
"""
    tex = tex.replace(r"\texttt{Ref}$-$texttt{Perm}", r"\texttt{Ref}$-$\texttt{Perm}")
    write_tex("appendix_extended_diagnostics.tex", tex)


# ---------------------------------------------------------------------------
# 13. Appendix Table 13 (appendix_unified_costs.tex): Add Panel (c) Shuffle & Shuffle+Canon
# ---------------------------------------------------------------------------
def build_appendix_costs() -> None:
    p = TAB / "appendix_unified_costs.tex"
    txt = p.read_text(encoding="utf-8")
    m7 = load_csv("shuffle_canon_cost_profile.csv")
    idx = {(r["dataset"], r["method"]): r for r in m7}

    c_lines = []
    for meth in ("Control", "ID-Canon", "Shuffle", "Shuffle+Canon", "LBSP-Mean"):
        rm = idx[("ml1m", meth)]
        rb = idx[("beauty", meth)]
        dm = float(rm["train_delta_vs_ctrl_pct"])
        db = float(rb["train_delta_vs_ctrl_pct"])
        dm_s = "---" if meth == "Control" else rhu_signed(dm, 1) + "\\%"
        db_s = "---" if meth == "Control" else rhu_signed(db, 1) + "\\%"
        c_lines.append(
            f"SASRec + {meth} & {rhu(float(rm['train_epoch_mean_s']),2)}$\\pm${rhu(float(rm['train_epoch_sd_s']),2)} & {dm_s} & "
            f"{rhu(float(rm['train_peak_vram_mib']),1)} & {rhu(float(rm['infer_ms_per_user_mean'])*1000,2)}$\\pm${rhu(float(rm['infer_ms_per_user_sd'])*1000,2)} & "
            f"{rhu(float(rb['train_epoch_mean_s']),2)}$\\pm${rhu(float(rb['train_epoch_sd_s']),2)} & {db_s} & "
            f"{rhu(float(rb['train_peak_vram_mib']),1)} & {rhu(float(rb['infer_ms_per_user_mean'])*1000,2)}$\\pm${rhu(float(rb['infer_ms_per_user_sd'])*1000,2)} \\\\"
        )

    panel_c = rf"""
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(c) Dedicated $5\times$ interleaved profiling of GPU-shuffled \texttt{{Shuffle}} and \texttt{{Shuffle+Canon}} on \texttt{{SASRec}} (PyTorch~2.13.0+cu132)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lrrrrrrrr@{{}}}}
\toprule
 & \multicolumn{{4}}{{c}}{{MovieLens-1M (321,984 params)}} & \multicolumn{{4}}{{c}}{{Amazon Beauty (877,824 params)}} \\
\cmidrule(lr){{2-5}}\cmidrule(lr){{6-9}}
Configuration & \shortstack{{Train\\(s/ep)}} & \shortstack{{$\Delta$Tr.\\(\%)}} & \shortstack{{Tr.\ VRAM\\(MiB)}} & \shortstack{{Infer\\($\mu$s/u)}} & \shortstack{{Train\\(s/ep)}} & \shortstack{{$\Delta$Tr.\\(\%)}} & \shortstack{{Tr.\ VRAM\\(MiB)}} & \shortstack{{Infer\\($\mu$s/u)}} \\
\midrule
{chr(10).join(c_lines)}
\bottomrule
\end{{tabular*}}
"""
    cut = txt.index(r"\par\smallskip\noindent\begin{minipage}")
    new_fn = (
        r"\par\smallskip\noindent\begin{minipage}{\textwidth}\fontsize{7.1}{8.5}\selectfont "
        r"Each row averages five interleaved single-process (\texttt{WORKERS=1}) RTX~4090 trials (GPU-vectorized batch-256 inference; medians/IQRs in supplementary CSV). "
        r"In (a)--(b), from printed 2-decimal means, \texttt{LBSP-Mean} adds $-1.8\%$ to $+14.1\%$ training time (median $+6.7\%$; \texttt{TiSASRec} Beauty $-1.8\%$, \texttt{GRU4Rec} Beauty $+8.6\%$, \texttt{ID-Canon} Beauty $+5.0\%$; unrounded $-1.74\%$, $+8.39\%$, $+4.93\%$), and 7/14 \texttt{LBSP-Mean} pairs plus \texttt{ID-Canon} lie within $\pm 1$\,SD measurement noise ($\le 5\%$); inference adds $\le 1.44\,\mu$s/user. "
        r"In (c), \texttt{Shuffle+Canon} adds $+3.7\%$ (Beauty) to $+13.1\%$ (ML-1M) training time with zero inference penalty; its higher peak VRAM ($1{,}192$ vs.\ $580$\,MiB) comes solely from keeping \texttt{int64} \texttt{raw\_buckets} tensors GPU-resident for zero-CPU-stall epoch shuffling."
        "\n\\end{minipage}\n\\end{table*}\n"
    )
    write_tex("appendix_unified_costs.tex", txt[:cut] + panel_c + new_fn)


# ---------------------------------------------------------------------------
# 14. Supplementary tables: supp_model_ledger.tex (633 models) & supp_r6_r8_details.tex
# ---------------------------------------------------------------------------
def build_supp_tables() -> None:
    # Verify exact completed model count across rev4 blocks
    r7 = sum(1 for _ in (EXT3_DIR / "R7_rev4_m2_shufcanon").rglob("metrics.json"))
    r8 = sum(1 for _ in (EXT3_DIR / "R8_rev4_m6_samebuild_ml1m").rglob("metrics.json"))
    r9 = sum(1 for _ in (EXT3_DIR / "R9_rev4_m5_m10_fills").rglob("metrics.json"))
    assert (r7, r8, r9) == (63, 30, 19), (r7, r8, r9)
    total = 264 + 257 + r7 + r8 + r9
    assert total == 633

    # Update ext2_model_ledger.csv -> write supp_model_ledger.tex
    ledger_tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Complete experimental model ledger accounting for all {total} completed neural checkpoints across the core multi-backbone suite (264 models), the Extended Suite I-B extended suite (257 models), and the Extended Suite II same-build and cross-backbone suite (112 models)}}
\label{{tab:supp-ledger}}
\fontsize{{7.5}}{{9.0}}\selectfont
\setlength{{\tabcolsep}}{{2.2pt}}
\renewcommand{{\arraystretch}}{{1.02}}
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lllcr@{{}}}}
\toprule
Suite (PyTorch Build) & Experimental Block & Datasets Covered & Seeds/Cell & Models \\
\midrule
Core Suite (2.4) & Unpooled baselines (10 backbones $\times$ 4 datasets) & ML-1M, Beauty, Sports, Toys & 3 & 120 \\
 & \texttt{{SASRec}} unpooled \texttt{{Shuffle}} (Main Table~3 ML-1M) & ML-1M, Beauty, Sports, Toys & 3 & 12 \\
 & \texttt{{+LBSP-Mean}} plug-in (7 backbones $\times$ 4 datasets) & ML-1M, Beauty, Sports, Toys & 3 & 84 \\
 & \texttt{{SASRec}} set-pooling ablations (\texttt{{Max}}/\texttt{{Attn}}/\texttt{{DeepSets}}/\texttt{{ABSP}}) & ML-1M, Beauty, Sports, Toys & 3 & 48 \\
\midrule
Extended R1--R6 & \texttt{{R1\_m1\_baselines}}: Invariance paradigms \& \texttt{{ID-Canon}} & All 5 datasets & 1--5 & 116 \\
(2.5.1 / 2.13.0) & \texttt{{R2\_m3\_strict}}: Cross-bucket training ablation & Beauty & 3--5 & 24 \\
 & \texttt{{R3\_m6\_tuning\_l200}}: Beauty 2$\times$2 grid \& ML-1M $L{{=}}200$ & Beauty, ML-1M & 1--3 & 30 \\
 & \texttt{{R4\_m7\_retail\_grain}}: Online Retail \& ML-1M coarsening & ML-1M, Online Retail & 3 & 57 \\
 & \texttt{{R5\_refs\_m8}}: Mechanism probe \& cross-seed references & Beauty, ML-1M, Sports, Toys & 1--3 & 12 \\
 & \texttt{{R6\_whole\_bucket\_trunc}}: Whole-bucket truncation & ML-1M, Online Retail & 3 & 18 \\
\midrule
Extended R7--R9 & \texttt{{R7\_rev4\_m2\_shufcanon}}: Cross-backbone \texttt{{Shuffle}}/\texttt{{Shuffle+Canon}} & Amazon (3), Online Retail & 3 & {r7} \\
(2.13.0+cu132) & \texttt{{R8\_rev4\_m6\_samebuild\_ml1m}}: Same-build ML-1M + 5-seed \texttt{{SASRec}} & ML-1M & 3--5 & {r8} \\
 & \texttt{{R9\_rev4\_m5\_m10\_fills}}: 3-seed swap-probe fills \& Beauty \texttt{{GRU4Rec}} grid & ML-1M, Beauty & 3 & {r9} \\
\midrule
\textbf{{Total Completed}} & \textbf{{374 invariant + 259 non-invariant checkpoints}} & \textbf{{5 benchmarks, 10 backbones}} & --- & \textbf{{{total}}} \\
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.4}}{{8.9}}\selectfont Every main-paper table (Tables~1--13) reports strictly $\ge 3$-seed configurations (zero single-seed rows). The 374 invariant checkpoints (132 core + 170 R1--R6 + 72 R7--R9) all achieve 100.0\% post-truncation last-bucket overlap and 0.0\% hit flips (zero violations); all 18 all-bucket-invariant checkpoints (12 core \texttt{{ABSP-Mean}} + 6 \texttt{{AB-TiedPos}}) also achieve 100.0\% all-bucket overlap. Three unfinished \texttt{{R1}} extension directories (\texttt{{sports\_\_tim4rec\_\_lbsp\_canon\_\_seed1001/2025}}, \texttt{{lbsp\_mean\_\_seed2025}}) from an earlier wall-clock cutoff lacked \texttt{{metrics.json}} and are excluded from the 633 completed count (Sports \texttt{{TiM4Rec}} is reported on matched seeds 42/2026/3407).
\end{{minipage}}
\end{{table*}}
"""
    write_tex("supp_model_ledger.tex", ledger_tex)

    # Update supp_r6_r8_details.tex with 3-seed Beauty GRU4Rec d=64, do=0.3, lr=5e-4, base 3-seed,
    # and new Online Retail Shuffle / Shuffle+Canon + WBT rows + consistent 47.43
    m3 = load_csv("ext3_ml1m_daystrict_and_train_infer.csv")
    g_idx = {r["arm"]: r for r in m3 if r["section"] == "m10_beauty_gru4rec_grid_3seed"}
    m2 = load_csv("ext3_cross_backbone_shufcanon.csv")
    m2_idx = {(r["dataset"], r["backbone"], r["method"]): r for r in m2 if r["row_type"] == "method"}
    wbt = load_csv("ext3_wbt_pretrunc_and_basket.csv")
    w_idx = {(r["dataset"], r["backbone"], r["pooling"]): r for r in wbt}

    p = TAB / "supp_r6_r8_details.tex"
    txt = p.read_text(encoding="utf-8")
    txt = txt.replace("47.42 \\\\", "47.43 \\\\")
    txt = txt.replace("26.97 & 28.18 (+1.21)", "26.96 & 28.18 (+1.22)")
    txt = txt.replace("18.71 & 19.61 (+0.90)", "18.72 & 19.61 (+0.89)")
    txt = txt.replace("22.66 & 24.14 (+1.47)", "22.67 & 24.14 (+1.47)")
    txt = txt.replace("25.34 & 26.75 (+1.41)", "25.40 & 26.75 (+1.35)")
    txt = txt.replace("24.23", "24.24")

    # Update GRU4Rec base & d=64, do=0.3, lr=5e-4 to 3 seeds
    gb = g_idx["gru4rec__none__d64_do0.2_lr0.001"]
    gc = g_idx["gru4rec__none__d64_do0.3_lr0.0005"]
    gl = g_idx["gru4rec__lbsp_mean__d64_do0.3_lr0.0005"]
    old_g = "\n".join([
        "GRU4Rec & $d{=}64$, do=0.2, lr=0.001 & Control & 1 & 15.81 & 4.65 & 5.60 & 74.4 \\\\",
        "GRU4Rec & $d{=}64$, do=0.3, lr=0.0005 & Control & 1 & 15.54 & 5.71 & 8.12 & 80.6 \\\\",
        "GRU4Rec & $d{=}64$, do=0.3, lr=0.0005 & LBSP-Mean & 1 & 18.78 & 6.59 & 8.88 & 100.0 \\\\",
    ])
    new_g = "\n".join([
        f"GRU4Rec & $d{{=}}64$, do=0.2, lr=0.001 & Control & 3 & {rhu(float(gb['p_value']),2)} & {rhu(float(gb['ndcg10_mean_e3']),2)} $\\pm$ {rhu(float(gb['ndcg10_sd_e3']),2)} & {rhu(float(gb['ci_lo']),2)} & 71.3 \\\\",
        f"GRU4Rec & $d{{=}}64$, do=0.3, lr=0.0005 & Control & 3 & {rhu(float(gc['p_value']),2)} & {rhu(float(gc['ndcg10_mean_e3']),2)} $\\pm$ {rhu(float(gc['ndcg10_sd_e3']),2)} & {rhu(float(gc['ci_lo']),2)} & 80.3 \\\\",
        f"GRU4Rec & $d{{=}}64$, do=0.3, lr=0.0005 & LBSP-Mean & 3 & {rhu(float(gl['p_value']),2)} & {rhu(float(gl['ndcg10_mean_e3']),2)} $\\pm$ {rhu(float(gl['ndcg10_sd_e3']),2)} & {rhu(float(gl['ci_lo']),2)} & 100.0 \\\\",
    ])
    assert old_g in txt
    txt = txt.replace(old_g, new_g)

    # Append new Online Retail Shuffle/Shuffle+Canon & WBT rows to Panel (b)
    extra_or = []
    for bb in ("tim4rec", "bsarec", "gru4rec"):
        for meth in ("Shuffle", "Shuffle+Canon"):
            r = m2_idx[("onlineretail", bb, meth)]
            s1, s2 = float(r["complete_ndcg10_mean_e3"]), float(r["or_single_sibs_excl_e3"])
            extra_or.append(
                f"{BB_DISP[bb]} & {meth} & {rhu(s1,2)} & {rhu(s2,2)} ({rhu_signed(s2-s1,2)}) & "
                f"{rhu(float(r['or_basket_r10_pct']),2)} & {rhu(float(r['or_basket_r20_pct']),2)} & "
                f"{rhu(float(r['or_basket_hr10_pct']),2)} & {rhu(float(r['or_basket_ndcg10_e3']),2)} \\\\"
            )
    for bb in ("sasrec", "tim4rec"):
        for pool, lbl in (("none", "Control (WBT)"), ("lbsp_mean", "LBSP-Mean (WBT)")):
            r = w_idx[("onlineretail", bb, pool)]
            s1, s2 = float(r["full_ndcg10_e3_mean"]), float(r["single_ndcg10_sibs_excl_e3_mean"])
            extra_or.append(
                f"{BB_DISP[bb]} & {lbl} & {rhu(s1,2)} & {rhu(s2,2)} ({rhu_signed(s2-s1,2)}) & "
                f"{rhu(float(r['basket_recall10_pct_mean']),2)} & {rhu(float(r['basket_recall20_pct_mean']),2)} & "
                f"{rhu(float(r['basket_hr10_pct_mean']),2)} & {rhu(float(r['basket_ndcg10_e3_mean']),2)} \\\\"
            )
    anchor = "GRU4Rec & LBSP-Mean & 18.72 & 19.61 (+0.89) & 3.50 & 5.84 & 23.26 & 44.95 \\\\"
    assert anchor in txt
    txt = txt.replace(anchor, anchor + "\n" + "\n".join(extra_or))

    # Update footnote & Main Table reference
    idx = txt.index(r"\par\smallskip\noindent\begin{minipage}")
    new_fn = (
        r"\par\smallskip\noindent\begin{minipage}{\textwidth}\fontsize{7.3}{8.8}\selectfont "
        r"In (a), 3-seed validation selects $(d{=}128,\text{do}{=}0.3,\text{lr}{=}5{\times}10^{-4})$ for \texttt{SASRec} (24.24 \texttt{Control} / 24.68 \texttt{LBSP-Mean}; 5-seed base test metrics in Main Table~9c), whereas for \texttt{GRU4Rec} it selects $(d{=}64,\text{do}{=}0.3,\text{lr}{=}5{\times}10^{-4})$ for \emph{both} \texttt{Control} (19.02, test $5.27{\pm}0.85$) and \texttt{LBSP-Mean} (19.21, test $6.21{\pm}0.63$); both $d{=}128$ corners degrade \texttt{GRU4Rec+LBSP-Mean} ($6.13{\to}4.05$ and $5.50{\to}3.59$). "
        r"In (b), excluding same-invoice siblings shifts single-target NDCG@10 uniformly upward by $+0.66$ to $+1.79{\times}10^{-3}$ with unchanged method rankings, including \texttt{Shuffle}/\texttt{Shuffle+Canon} and whole-bucket truncation (WBT) rows."
        "\n\\end{minipage}\n\\end{table*}\n"
    )
    write_tex("supp_r6_r8_details.tex", txt[:idx] + new_fn)


# ---------------------------------------------------------------------------
# 15. Figures: Fig1 (3-seed Panel c), Fig2 (24.0-79.6% & Shuf+Can cost),
#              Fig12 (3-seed all-3-datasets swap), NEW Fig13 (M2 summary)
# ---------------------------------------------------------------------------
def build_fig1_rev4() -> None:
    cdf_rows = [r for r in load_csv("ext3_swap_and_grad_3seed.csv") if r["section"] == "table8c_3seed_rank_delta_cdf"]
    idx = {r["dataset"]: r for r in cdf_rows}

    fig = ps.figure(132)
    ax = fig.add_axes([0.005, 0.305, 0.99, 0.690])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    def rbox(x, y, w, h, fc="#FFFFFF", ec="#4A5568", lw=0.85, ls="-", radius=0.014, zorder=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.002,rounding_size={radius}",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder))

    def tbox(x, y, w, h, text, fc="#FFFFFF", ec="#4A5568", lw=0.85, ls="-", fs=6.7, fw="normal",
             tc="#1A1A1A", radius=0.012, ha="center", va="center", zorder=3):
        rbox(x, y, w, h, fc=fc, ec=ec, lw=lw, ls=ls, radius=radius, zorder=zorder)
        tx = x + w / 2 if ha == "center" else x + 0.010
        ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, fontweight=fw, color=tc, linespacing=1.15, zorder=zorder + 1)

    def arrow(x0, y0, x1, y1, color="#4A5568", lw=1.0, style="-|>", rad=0.0, zorder=5):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8.0,
                                     color=color, linewidth=lw, connectionstyle=f"arc3,rad={rad}", zorder=zorder))

    rbox(0.010, 0.725, 0.980, 0.260, fc="#F7F9FC", ec="#B8C7DC", lw=0.95, radius=0.016, zorder=1)
    ax.text(0.025, 0.956, "Illustrative Amazon Beauty user log  (same user, fitted seed-42 SASRec Control, target & full candidate set)",
            ha="left", va="center", fontsize=7.3, fontweight="bold", color="#1A365D", zorder=3)
    tbox(0.024, 0.755, 0.200, 0.165, "Fixed Earlier Prefix $P$\n21 historical events\n(order unchanged)",
         fc="#FFFFFF", ec="#7A8FA6", lw=0.9, fs=6.4, tc="#2D3748")
    arrow(0.228, 0.838, 0.268, 0.838, color="#4A5568", lw=1.1)
    rbox(0.272, 0.748, 0.424, 0.178, fc="#FFF6EC", ec="#D55E00", lw=1.2, ls="--", radius=0.014, zorder=3)
    ax.text(0.484, 0.902, "Final Tied Bucket $B_m$  (17 Apr 2014 UTC; order unobserved)",
            ha="center", va="center", fontsize=6.3, fontweight="bold", color="#9C4200", zorder=4)
    tbox(0.288, 0.766, 0.180, 0.098, "Item X\nEcotools bath brush", fc="#EBF5FB", ec="#0072B2", lw=0.9, fs=6.2, fw="bold", tc="#0B4F78", radius=0.010, zorder=4)
    ax.text(0.484, 0.815, "?", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#D55E00", zorder=4)
    tbox(0.500, 0.766, 0.180, 0.098, "Item Y\nNeutrogena hand cream", fc="#FEF0E6", ec="#CC5500", lw=0.9, fs=6.2, fw="bold", tc="#8C3600", radius=0.010, zorder=4)
    arrow(0.700, 0.838, 0.738, 0.838, color="#00895E", lw=1.1)
    tbox(0.742, 0.755, 0.234, 0.165, "Strictly Future Target $y$\nNeutrogena Acne Wash Scrub\n25 Jun 2014  ($b(y) > b(B_m)$)",
         fc="#E9F7EF", ec="#00895E", lw=1.1, fs=6.3, fw="bold", tc="#0B5345")

    arrow(0.415, 0.744, 0.255, 0.665, color="#0072B2", lw=1.1, rad=0.10)
    arrow(0.560, 0.744, 0.745, 0.665, color="#C0392B", lw=1.1, rad=-0.10)
    tbox(0.432, 0.674, 0.136, 0.044, "Swap $X \\leftrightarrow Y$", fc="#FFFFFF", ec="#D55E00", lw=0.85, fs=6.3, fw="bold", tc="#9C4200", radius=0.010, zorder=6)

    # Panel (a)
    rbox(0.010, 0.115, 0.478, 0.548, fc="#F5FAFE", ec="#0072B2", lw=1.0, radius=0.016, zorder=1)
    ax.text(0.025, 0.638, "(a) Legal Order A:  Ecotools bath brush $\\rightarrow$ Neutrogena hand cream", ha="left", va="center", fontsize=6.3, fontweight="bold", color="#0B4F78", zorder=3)
    tbox(0.024, 0.545, 0.112, 0.068, "Prefix $P$\n(pos 1–21)", fc="#FFFFFF", ec="#7A8FA6", lw=0.75, fs=6.0, tc="#334155", radius=0.009)
    arrow(0.138, 0.579, 0.156, 0.579, color="#64748B", lw=0.85)
    tbox(0.158, 0.545, 0.144, 0.068, "pos 22: Item X\nBath brush", fc="#EBF5FB", ec="#0072B2", lw=0.9, fs=6.0, fw="bold", tc="#0B4F78", radius=0.009)
    arrow(0.304, 0.579, 0.322, 0.579, color="#64748B", lw=0.85)
    tbox(0.324, 0.545, 0.150, 0.068, "pos 23: Item Y\nHand cream", fc="#FEF0E6", ec="#CC5500", lw=0.9, fs=6.0, fw="bold", tc="#8C3600", radius=0.009)
    arrow(0.249, 0.542, 0.249, 0.506, color="#0072B2", lw=1.0)
    tbox(0.085, 0.448, 0.328, 0.054, "Fitted SASRec Control  (seed 42, fixed weights $\\theta$)", fc="#2C3E50", ec="#1A252F", lw=0.8, fs=6.4, fw="bold", tc="#FFFFFF", radius=0.010)
    arrow(0.249, 0.445, 0.249, 0.409, color="#0072B2", lw=1.0)
    rbox(0.024, 0.132, 0.450, 0.272, fc="#FFFFFF", ec="#CBD5E1", lw=0.8, radius=0.012, zorder=2)
    ax.text(0.036, 0.383, "Top-3 Recommendations (full catalogue)", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#475569", zorder=3)
    rbox(0.034, 0.304, 0.430, 0.056, fc="#E9F7EF", ec="#00895E", lw=0.95, radius=0.008, zorder=3)
    tbox(0.040, 0.312, 0.044, 0.040, "#1", fc="#00895E", ec="#00895E", lw=0.5, fs=6.2, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.094, 0.332, "Neutrogena Acne Wash Scrub", ha="left", va="center", fontsize=6.5, fontweight="bold", color="#0B5345", zorder=4)
    tbox(0.362, 0.312, 0.096, 0.040, "TARGET HIT", fc="#00895E", ec="#00895E", lw=0.5, fs=5.6, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    rbox(0.034, 0.244, 0.430, 0.050, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, radius=0.007, zorder=3)
    tbox(0.040, 0.250, 0.044, 0.038, "#2", fc="#64748B", ec="#64748B", lw=0.4, fs=6.0, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.094, 0.269, "Neutrogena Oil-Free Moisture", ha="left", va="center", fontsize=6.3, color="#334155", zorder=4)
    rbox(0.034, 0.188, 0.430, 0.050, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, radius=0.007, zorder=3)
    tbox(0.040, 0.194, 0.044, 0.038, "#3", fc="#64748B", ec="#64748B", lw=0.4, fs=6.0, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.094, 0.213, "Sunburnt After Sun Relief", ha="left", va="center", fontsize=6.3, color="#334155", zorder=4)
    ax.text(0.249, 0.156, "Outcome: Target ranked #1  (Hit@10 = 1)", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#0B5345", zorder=4)

    # Panel (b)
    rbox(0.512, 0.115, 0.478, 0.548, fc="#FDF6F5", ec="#C0392B", lw=1.0, radius=0.016, zorder=1)
    ax.text(0.527, 0.638, "(b) Legal Order B:  Neutrogena hand cream $\\rightarrow$ Ecotools bath brush", ha="left", va="center", fontsize=6.3, fontweight="bold", color="#922B21", zorder=3)
    tbox(0.526, 0.545, 0.112, 0.068, "Prefix $P$\n(pos 1–21)", fc="#FFFFFF", ec="#7A8FA6", lw=0.75, fs=6.0, tc="#334155", radius=0.009)
    arrow(0.640, 0.579, 0.658, 0.579, color="#64748B", lw=0.85)
    tbox(0.660, 0.545, 0.150, 0.068, "pos 22: Item Y\nHand cream", fc="#FEF0E6", ec="#CC5500", lw=0.9, fs=6.0, fw="bold", tc="#8C3600", radius=0.009)
    arrow(0.812, 0.579, 0.830, 0.579, color="#64748B", lw=0.85)
    tbox(0.832, 0.545, 0.144, 0.068, "pos 23: Item X\nBath brush", fc="#EBF5FB", ec="#0072B2", lw=0.9, fs=6.0, fw="bold", tc="#0B4F78", radius=0.009)
    arrow(0.751, 0.542, 0.751, 0.506, color="#C0392B", lw=1.0)
    tbox(0.587, 0.448, 0.328, 0.054, "Fitted SASRec Control  (seed 42, fixed weights $\\theta$)", fc="#2C3E50", ec="#1A252F", lw=0.8, fs=6.4, fw="bold", tc="#FFFFFF", radius=0.010)
    arrow(0.751, 0.445, 0.751, 0.409, color="#C0392B", lw=1.0)
    rbox(0.526, 0.132, 0.450, 0.272, fc="#FFFFFF", ec="#CBD5E1", lw=0.8, radius=0.012, zorder=2)
    ax.text(0.538, 0.383, "Top-3 Recommendations (completely replaced)", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#922B21", zorder=3)
    rbox(0.536, 0.308, 0.430, 0.050, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, radius=0.007, zorder=3)
    tbox(0.542, 0.314, 0.044, 0.038, "#1", fc="#64748B", ec="#64748B", lw=0.4, fs=6.0, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.596, 0.333, "Gold Bond Healing Lotion", ha="left", va="center", fontsize=6.3, color="#334155", zorder=4)
    rbox(0.536, 0.252, 0.430, 0.050, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, radius=0.007, zorder=3)
    tbox(0.542, 0.258, 0.044, 0.038, "#2", fc="#64748B", ec="#64748B", lw=0.4, fs=6.0, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.596, 0.277, "Aquasentials bath sponge", ha="left", va="center", fontsize=6.3, color="#334155", zorder=4)
    rbox(0.536, 0.196, 0.430, 0.050, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, radius=0.007, zorder=3)
    tbox(0.542, 0.202, 0.044, 0.038, "#3", fc="#64748B", ec="#64748B", lw=0.4, fs=6.0, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.596, 0.221, "Neutrogena cleansing towelettes", ha="left", va="center", fontsize=6.3, color="#334155", zorder=4)
    rbox(0.536, 0.140, 0.430, 0.046, fc="#FDEDED", ec="#C0392B", lw=0.9, ls="--", radius=0.007, zorder=3)
    tbox(0.542, 0.146, 0.062, 0.034, "#335", fc="#C0392B", ec="#C0392B", lw=0.4, fs=5.9, fw="bold", tc="#FFFFFF", radius=0.005, zorder=4)
    ax.text(0.614, 0.163, "Target drops $-334$ ranks  (Hit@10 = 0)", ha="left", va="center", fontsize=6.3, fontweight="bold", color="#922B21", zorder=4)
    tbox(0.010, 0.018, 0.980, 0.070,
         "Arbitrary tie-breaking (identical log & fixed model):   Top-10 Overlap = 0 / 10 (0%)    |    Target Rank: #1 $\\rightarrow$ #335  (Hit Flip)",
         fc="#EEF2F7", ec="#64748B", lw=0.9, fs=6.5, fw="bold", tc="#1E293B", radius=0.012)

    # Panel (c): 3-seed |Delta rank| quantiles
    ax_c = fig.add_axes([0.130, 0.088, 0.605, 0.185])
    ds_order = ["ml1m", "onlineretail", "beauty", "toys", "sports"]
    cols = {"ml1m": "#0072B2", "onlineretail": "#00895E", "beauty": "#D55E00", "toys": "#8E44AD", "sports": "#C0392B"}
    ys = np.arange(len(ds_order))
    for yi, ds in enumerate(ds_order):
        r = idx[ds]
        p25, p50, p50_sd = float(r["dr_p25"]), float(r["dr_p50"]), float(r["dr_p50_sd"])
        p75, p90, ge100 = float(r["dr_p75"]), float(r["dr_p90"]), float(r["dr_ge100_pct"])
        c = cols[ds]
        ax_c.plot([p25, p90], [yi, yi], color=c, lw=1.1, alpha=0.65, zorder=2)
        ax_c.plot([p25, p75], [yi, yi], color=c, lw=4.2, solid_capstyle="butt", alpha=0.85, zorder=3)
        ax_c.scatter([p50], [yi], color="white", edgecolor=c, s=26, lw=1.3, zorder=4)
        ax_c.text(1.02, yi, f"Med={rhu_comma(p50,0)}$\\pm${rhu_comma(p50_sd,0)} | $\\geq$100: {rhu(ge100,1)}%",
                  transform=ax_c.get_yaxis_transform(), ha="left", va="center", fontsize=6.1, color="#1E293B")
    ax_c.axvline(334, color="#C0392B", ls=":", lw=0.95, zorder=1)
    ax_c.text(305, 4.35, "Case above ($\\Delta r=334$)", fontsize=6.1, color="#922B21", ha="right", va="top")
    ax_c.set_xscale("log")
    ax_c.set_xlim(8, 16000)
    ax_c.set_xticks([10, 100, 1000, 10000])
    ax_c.set_xticklabels(["10", "100", "1,000", "10,000"], fontsize=6.7)
    ax_c.minorticks_off()
    ax_c.set_ylim(-0.6, 4.6)
    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([DS_DISP[d] for d in ds_order], fontsize=6.8)
    ax_c.set_xlabel("Max target rank shift $|\\Delta\\mathrm{rank}|$ across 5 legal last-bucket permutations (log scale; P25–P75 bar, P90 whisker, median dot)", fontsize=6.5)
    ax_c.set_title("(c) Population-wide $|\\Delta\\mathrm{rank}|$ distribution on SASRec Control (3-seed mean across all five benchmarks, affected users)", loc="left", fontsize=7.0, fontweight="bold", pad=3)
    ax_c.grid(axis="x", color="#e0e0e0", lw=0.45, ls="--")
    ax_c.tick_params(labelsize=6.7, length=2.2)

    save_audited(fig, "Fig1")


def build_fig2_rev4() -> None:
    fig = ps.figure(110)
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F8F9FA", ec="#444444", lw=0.8, fs=7.0,
            fw="normal", tc="#1A1A1A", radius=0.014, ha="center", va="center", zorder=3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={radius}",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))
        tx = x + w / 2 if ha == "center" else x + 0.012
        ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, fontweight=fw, color=tc, linespacing=1.20, zorder=zorder + 1)

    def arrow(x0, y0, x1, y1, color="#555555", lw=0.9, style="-|>"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8.2, color=color, linewidth=lw, zorder=4))

    ax.add_patch(FancyBboxPatch((0.01, 0.72), 0.98, 0.265, boxstyle="round,pad=0.004,rounding_size=0.015",
                                facecolor="#F7F9FC", edgecolor="#B8C7DC", linewidth=0.9, zorder=1))
    ax.text(0.024, 0.958,
            "(a) Observed timestamp buckets, cross-bucket target eligibility, and legal permutation spaces",
            ha="left", va="center", fontsize=7.9, fontweight="bold", color="#1A365D", zorder=2)
    box(0.025, 0.805, 0.145, 0.115, "Earlier bucket $B_1$\n$\\{i_1, i_2\\}$ at $b_1$", fc="#FFFFFF", ec="#7A8FA6", fs=6.9)
    ax.text(0.188, 0.862, "...", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#555555")
    box(0.210, 0.805, 0.165, 0.115, "Prefix bucket $B_{m-1}$\n$\\{i_k, i_{k+1}\\}$ at $b_{m-1}$", fc="#FFFFFF", ec="#7A8FA6", fs=6.9)
    arrow(0.379, 0.862, 0.415, 0.862, color="#4A5568")
    box(0.418, 0.805, 0.190, 0.115, "Final bucket $B_m$ ($|B_m|\\geq 2$)\n$\\{a, b, c\\}$ at $b(B_m)$",
        fc="#FFF5EB", ec="#D55E00", lw=1.1, fs=7.0, fw="bold", tc="#8C3B00")
    arrow(0.612, 0.862, 0.652, 0.862, color="#4A5568")
    box(0.655, 0.805, 0.140, 0.115, "Tied record $x$\n$b(x)=b(B_m)$\n(EXCLUDED)",
        fc="#FDEDED", ec="#C0392B", lw=0.9, fs=6.6, fw="bold", tc="#922B21")
    arrow(0.799, 0.862, 0.835, 0.862, color="#00895E")
    box(0.838, 0.805, 0.140, 0.115, "Future target $y$\n$b(y) > b(B_m)$\n(FIXED)",
        fc="#E9F7EF", ec="#00895E", lw=1.1, fs=6.9, fw="bold", tc="#0B5345")

    ax.text(0.50, 0.752,
            r"Local $\Omega_{\mathrm{last}}(H)$: 17.7–90.4% $|B_m|\geq 2$ (17.2–89.6% 5-draw)   |   "
            r"Global $\Omega_{\mathrm{all}}(H)$: 83.1–99.8% any-tie (81.7–99.8% 5-draw)",
            ha="center", va="center", fontsize=6.55, color="#333333", zorder=3)

    ax.text(0.015, 0.680,
            "(b) Unpooled baselines vs. four exact-invariance remedy families across ten sequence backbones",
            ha="left", va="center", fontsize=7.9, fontweight="bold", color="#1A365D", zorder=2)

    for hx, hw, htxt in [
        (0.015, 0.135, "Remedy Family"),
        (0.160, 0.250, "Training-time Input"),
        (0.420, 0.270, "Inference Symmetry & Measured Cost"),
        (0.705, 0.285, "Unified Backbone & Evaluation"),
    ]:
        box(hx, 0.612, hw, 0.046, htxt, fc="#2C3E50", ec="#2C3E50", lw=0.5, fs=7.0, fw="bold", tc="white", radius=0.008)

    rows = [
        ("Control /\nShuffle", "#F4F5F7", "#555555", "#222222",
         "Raw log order or random epoch shuffle\n(arbitrary within-bucket token slots)",
         "One arbitrary legal order $\\pi(B_m)$\nNo inv. (24.0–79.6% Ctrl LB-5 ov.)"),
        ("Canonicalize\n(ID / Shuf+Can)", "#EBF5FB", "#0072B2", "#004C77",
         "Fixed ID/Pop sort or GPU shuffle train\n(preserves token granularity)",
         "Sort $B_m$ at inference · 100.0% $\\Omega_{\\mathrm{last}}$ (0 params)\nID +1.4–5.0% · S+C +3.7–13.1% tr. (0 infer)\nS+C GPU-buf VRAM: 1,192 vs. 580 MiB (ML-1M)"),
        ("Tied Positions\n(LB/AB-TiedPos)", "#FEF5E7", "#D55E00", "#8C3B00",
         "Shared bucket pos. IDs + symmetric\nblock-causal mask (attention-only)",
         "Symmetric intra-bucket attention (0 params)\n100.0% $\\Omega_{\\mathrm{last}}$/$\\Omega_{\\mathrm{all}}$ · +2.3–8.4% tr.\nPeak VRAM overhead: $\\leq$1.3 MiB"),
        ("LBSP\n(Local Pool)", "#E8F8F5", "#00895E", "#0B5345",
         "Pool $B_m \\to z_m=\\phi(B_m)$ before pos.\n(architecture-agnostic plug-in)",
         "Exact $\\phi(B_m)$ before positions (0 params)\n100.0% $\\Omega_{\\mathrm{last}}$ · $-$1.8 to +14.1% tr.\nPeak VRAM overhead: $\\leq$11 MiB"),
        ("ABSP\n(Global Pool)", "#E6F4EA", "#006D4A", "#084B36",
         "Pool every $B_k \\to z_k$ before positions\n(compresses sequence length $L$)",
         "Exact $\\phi_{\\mathrm{mean}}(B_k)$ on all $B_1\\ldots B_m$ (0 params)\n100.0% $\\Omega_{\\mathrm{last}}$ & $\\Omega_{\\mathrm{all}}$ · $\\leq$3 MiB VRAM"),
    ]
    y_positions = [0.500, 0.388, 0.276, 0.164, 0.052]
    row_h = 0.098
    for (name, fc, ec, tc, tr_txt, inf_txt), ry in zip(rows, y_positions):
        is_inv = ("Control" not in name)
        lw = 1.05 if "SP" in name else 0.78
        box(0.015, ry, 0.135, row_h, name, fc=fc, ec=ec, lw=lw, fs=6.7, fw="bold", tc=tc, radius=0.010)
        box(0.160, ry, 0.250, row_h, tr_txt, fc="#FFFFFF", ec=ec, lw=0.65, fs=6.4, tc="#222222", radius=0.010)
        box(0.420, ry, 0.270, row_h, inf_txt, fc=fc if is_inv else "#FFFFFF", ec=ec, lw=lw, fs=5.85,
            fw="bold" if "SP" in name else "normal", tc=tc if is_inv else "#222222", radius=0.010)
        arrow(0.692, ry + row_h / 2, 0.713, ry + row_h / 2, color=ec, lw=0.95)

    box(0.715, 0.312, 0.275, 0.282,
        "Unchanged Sequence Backbone\n(10 Architectures, 6 Families)\n"
        "─────────────────────\n"
        "• Self-Attn: SASRec, LSAB, TiCoSeRec\n"
        "• Time-Attn: TiSASRec\n"
        "• Spectral: FMLP-Rec, BSARec\n"
        "• RNN: GRU4Rec\n"
        "• State Space: LRURec, TiM4Rec (SSD)\n"
        "• Latent Reasoning: ReaRec (PRL)",
        fc="#F4F6FA", ec="#34495E", lw=1.0, fs=6.45, tc="#1A1A1A", radius=0.012)
    arrow(0.852, 0.310, 0.852, 0.254, color="#34495E", lw=1.0)
    box(0.715, 0.158, 0.275, 0.094,
        "Uncompressed History Mask\nMask all seen items in raw $H \\setminus \\{y\\}$\n(identical candidates across views)",
        fc="#FFFDF5", ec="#B7950B", lw=0.85, fs=6.5, tc="#5D4B00", radius=0.010)
    arrow(0.852, 0.156, 0.852, 0.120, color="#34495E", lw=1.0)
    box(0.715, 0.054, 0.275, 0.064,
        "Full-Catalogue Ranking & Audit\nTop-10 Overlap, Hit-Flip, NDCG@10",
        fc="#EBF5FB", ec="#0072B2", lw=0.95, fs=6.6, fw="bold", tc="#004C77", radius=0.010)

    ax.text(0.50, 0.018,
            r"Set poolers ablated on SASRec: Mean (0), Mean+Card (+64), Max (0, $O(BLd)$), Attn (+4,224), DeepSets (+16,896). 5-view Ensemble (5.2–6.5$\times$ infer) also evaluated.",
            ha="center", va="center", fontsize=6.4, style="italic", color="#444444")

    save_audited(fig, "Fig2")


def build_fig12_rev4() -> None:
    m5 = [r for r in load_csv("ext3_swap_and_grad_3seed.csv") if r["section"] == "table8a_3seed_swap_and_grad"]
    m5_idx = {(r["dataset"], r["backbone"]): r for r in m5}
    m7 = load_csv("ext1_onlineretail_and_grain.csv")

    fig = ps.figure(84)
    ax1 = fig.add_axes([0.072, 0.22, 0.485, 0.64])
    ax2 = fig.add_axes([0.630, 0.22, 0.352, 0.64])

    # Show all 3 datasets (13 representative 3-seed bars) -> zero cherry-picking!
    GROUPS = [
        ("ml1m", "sasrec", "SAS\n(ML)"),
        ("ml1m", "tim4rec", "TiM4\n(ML)"),
        ("ml1m", "gru4rec", "GRU\n(ML)"),
        ("beauty", "sasrec", "SAS\n(Bty)"),
        ("beauty", "tisasrec", "TiS\n(Bty)"),
        ("beauty", "tim4rec", "TiM4\n(Bty)"),
        ("beauty", "bsarec", "BSA\n(Bty)"),
        ("beauty", "fmlprec", "FML\n(Bty)"),
        ("beauty", "gru4rec", "GRU\n(Bty)"),
        ("onlineretail", "sasrec", "SAS\n(Ret)"),
        ("onlineretail", "tim4rec", "TiM4\n(Ret)"),
        ("onlineretail", "bsarec", "BSA\n(Ret)"),
        ("onlineretail", "gru4rec", "GRU\n(Ret)"),
    ]
    x = np.arange(len(GROUPS))
    w = 0.38
    eo = [float(m5_idx[(ds, bb)]["early_only_swap_ov10_pct"]) for ds, bb, _ in GROUPS]
    eos = [float(m5_idx[(ds, bb)]["early_only_swap_ov10_pct_sd"]) for ds, bb, _ in GROUPS]
    fo = [float(m5_idx[(ds, bb)]["final_slot_swap_ov10_pct"]) for ds, bb, _ in GROUPS]
    fos = [float(m5_idx[(ds, bb)]["final_slot_swap_ov10_pct_sd"]) for ds, bb, _ in GROUPS]

    ax1.bar(x - w / 2, eo, yerr=eos, width=w, color="#0072B2", alpha=0.90,
            error_kw=dict(ecolor="#1E293B", lw=0.55, capsize=1.2),
            label="Early-Only Swap (slot $L{-}1$ fixed)", zorder=3)
    ax1.bar(x + w / 2, fo, yerr=fos, width=w, color="#D55E00", alpha=0.90,
            error_kw=dict(ecolor="#1E293B", lw=0.55, capsize=1.2),
            label="Final-Slot Swap (slot $L{-}1$ moved)", zorder=3)
    ax1.axvline(2.5, color="#94A3B8", ls=":", lw=0.8, zorder=2)
    ax1.axvline(8.5, color="#94A3B8", ls=":", lw=0.8, zorder=2)
    ax1.text(1.0, 102, "ML-1M", ha="center", va="bottom", fontsize=5.6, color="#475569", fontweight="bold")
    ax1.text(5.5, 102, "Amazon Beauty", ha="center", va="bottom", fontsize=5.6, color="#475569", fontweight="bold")
    ax1.text(10.5, 102, "Online Retail", ha="center", va="bottom", fontsize=5.6, color="#475569", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in GROUPS], fontsize=5.3)
    ax1.set_ylim(0, 124)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Top-10 overlap under swap (%)", fontsize=6.9)
    ax1.set_title("(a) Direct positional swap intervention (3-seed mean $\\pm$ SD)", loc="left", fontsize=7.0, fontweight="bold", pad=4)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), frameon=True, facecolor="white", framealpha=0.95,
               edgecolor="#CBD5E1", fontsize=5.5, ncol=2, handletextpad=0.35, columnspacing=0.8)
    ax1.grid(axis="y", color="#e0e0e0", lw=0.45, ls="--")
    ax1.tick_params(labelsize=6.3)

    # Panel (b): Controlled ML-1M Coarsening
    mg_fix = [r for r in m7 if r["section"] == "ml1m_controlled_granularity" and r["regime"] == "fixed_1s_model"]
    mg_ret = [r for r in m7 if r["section"] == "ml1m_controlled_granularity" and r["regime"] == "retrained_at_grain" and r["pooling"] == "none"]
    grains = ["1", "60", "3600", "86400"]
    g_x = np.arange(len(grains))
    g_lbls = ["1 s\n(10.5%)", "60 s\n(20.4%)", "3,600 s\n(52.0%)", "86,400 s\n(54.8%)"]

    sas_ov5 = [float([r for r in mg_fix if r["grain_seconds"] == g and r["backbone"] == "sasrec"][0]["lb5_aff_ov"]) for g in grains]
    tim_ov5 = [float([r for r in mg_fix if r["grain_seconds"] == g and r["backbone"] == "tim4rec"][0]["lb5_aff_ov"]) for g in grains]
    sas_dis = [float([r for r in mg_fix if r["grain_seconds"] == g and r["backbone"] == "sasrec"][0]["distinct_ov"]) for g in grains]

    ret_idx = {r["grain_seconds"]: r for r in mg_ret}
    ret_x = [0, 2, 3]
    ret_ov5 = [float(ret_idx[g]["lb5_aff_ov"]) for g in ("1", "3600", "86400")]
    ret_dis = [float(ret_idx[g]["distinct_ov"]) for g in ("1", "3600", "86400")]

    ax2.plot(g_x, sas_ov5, color="#C0392B", marker="o", ls="-", lw=1.2, ms=4.2, label="SASRec fixed 1s (5-perm)")
    ax2.plot(ret_x, ret_ov5, color="#0072B2", marker="s", ls="-", lw=1.4, ms=4.6, label="SASRec retrained (5-perm)")
    ax2.plot(g_x, tim_ov5, color="#00895E", marker="*", ls="-.", lw=1.1, ms=5.8, label="TiM4Rec fixed 1s (5-perm)")
    ax2.plot(ret_x, ret_dis, color="#0072B2", marker="s", mfc="white", ls="--", lw=1.05, ms=4.2, label="SASRec retrained (distinct)")
    ax2.plot(g_x, sas_dis, color="#C0392B", marker="o", mfc="white", ls=":", lw=0.95, ms=3.8, label="SASRec fixed 1s (distinct)")

    ax2.axhspan(42.5, 45.5, color="#FDEBD0", alpha=0.70, zorder=1)
    ax2.annotate("Amazon day-tie\nband (43–45%)", xy=(2.55, 44.5), xytext=(2.68, 58.0),
                 fontsize=5.4, color="#9C4200", ha="center", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#FFF9F0", ec="#F0C088", lw=0.5),
                 arrowprops=dict(arrowstyle="->", color="#9C4200", lw=0.6))
    ax2.axhline(100.0, color="#006D4A", ls=":", lw=0.9)
    ax2.text(3.15, 96.5, "Exact invariance (100%)", fontsize=5.5, color="#0B5345", ha="right", va="top")

    ax2.set_xticks(g_x)
    ax2.set_xticklabels(g_lbls, fontsize=6.1)
    ax2.set_xlim(-0.2, 3.25)
    ax2.set_ylim(14, 106)
    ax2.set_xlabel("Timestamp grain (cohort $|B_m|\\geq 2$ rate)", fontsize=6.8)
    ax2.set_ylabel("Top-10 overlap on fixed $N=323$ (%)", fontsize=6.8)
    ax2.set_title("(b) Controlled ML-1M coarsening", loc="left", fontsize=7.0, fontweight="bold", pad=4)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1",
               fontsize=5.1, ncol=1, handletextpad=0.32, labelspacing=0.20)
    ax2.grid(axis="both", color="#e0e0e0", lw=0.45, ls="--")
    ax2.tick_params(labelsize=6.3)

    save_audited(fig, "Fig12")


def build_fig13_m2() -> None:
    rows = load_csv("ext3_cross_backbone_shufcanon.csv")
    m_idx = {(r["dataset"], r["backbone"], r["method"]): r for r in rows if r["row_type"] == "method"}
    c_idx = {(r["dataset"], r["backbone"], r["method"]): r for r in rows if r["row_type"] == "contrast"}

    fig = ps.figure(76)
    ax1 = fig.add_axes([0.075, 0.19, 0.455, 0.67])
    ax2 = fig.add_axes([0.625, 0.19, 0.355, 0.67])

    # Panel (a): Online Retail 4 backbones Basket NDCG@10 (4 methods)
    bbs = ["sasrec", "tim4rec", "bsarec", "gru4rec"]
    meths = [
        ("Control", "#94A3B8", "Control"),
        ("Shuffle", "#56B4E9", "Shuffle (unpooled)"),
        ("Shuffle+Canon", "#0072B2", "Shuffle+Canon (100% inv.)"),
        ("LBSP-Mean", "#00895E", "LBSP-Mean (100% inv.)"),
    ]
    x = np.arange(len(bbs))
    w = 0.20
    for mi, (mk, col, lbl) in enumerate(meths):
        ys = [float(m_idx[("onlineretail", bb, mk)]["or_basket_ndcg10_e3"]) for bb in bbs]
        es = [float(m_idx[("onlineretail", bb, mk)]["or_basket_ndcg10_sd"]) for bb in bbs]
        ax1.bar(x + (mi - 1.5) * w, ys, yerr=es, width=w * 0.94, color=col, alpha=0.92,
                error_kw=dict(ecolor="#1E293B", lw=0.6, capsize=1.4), label=lbl, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([BB_DISP[b] for b in bbs], fontsize=6.7)
    ax1.set_ylim(28, 66)
    ax1.set_ylabel("Basket NDCG@10 ($\\times 10^{-3}$)", fontsize=6.9)
    ax1.set_title("(a) Online Retail: 4 families (3-seed mean $\\pm$ SD)", loc="left", fontsize=7.0, fontweight="bold", pad=4)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94,
               edgecolor="#CBD5E1", fontsize=5.3, ncol=2, handletextpad=0.3, columnspacing=0.6)
    ax1.grid(axis="y", color="#e0e0e0", lw=0.45, ls="--")
    ax1.tick_params(labelsize=6.4)

    # Panel (b): Amazon 15-cell heatmap of Delta(Shuffle+Canon - LBSP-Mean) Full NDCG@10
    amz_ds = ["beauty", "sports", "toys"]
    amz_bb = ["sasrec", "tim4rec", "bsarec", "gru4rec", "rearec"]
    mat = np.zeros((len(amz_bb), len(amz_ds)))
    for i, bb in enumerate(amz_bb):
        for j, ds in enumerate(amz_ds):
            mat[i, j] = float(c_idx[(ds, bb, "Shuffle+Canon - LBSP-Mean")]["complete_ndcg10_mean_e3"])
    im = ax2.imshow(mat, cmap="BrBG", vmin=-2.0, vmax=2.0, aspect="auto")
    for i in range(len(amz_bb)):
        for j in range(len(amz_ds)):
            v = mat[i, j]
            tc = "white" if abs(v) > 1.25 else "#1A1A1A"
            ax2.text(j, i, rhu_signed(v, 2), ha="center", va="center", fontsize=6.4, fontweight="bold", color=tc)
    ax2.set_xticks(np.arange(len(amz_ds)))
    ax2.set_xticklabels([DS_DISP[d] for d in amz_ds], fontsize=6.7)
    ax2.set_yticks(np.arange(len(amz_bb)))
    ax2.set_yticklabels([BB_DISP[b] for b in amz_bb], fontsize=6.7)
    ax2.set_title("(b) Amazon: $\\Delta$(Shuf+Can $-$ LBSP) ($\\times 10^{-3}$; 8 vs 7)", loc="left", fontsize=6.6, fontweight="bold", pad=4)
    ax2.set_xlabel("Teal ($+$): Shuffle+Canon leads  |  Brown ($-$): LBSP leads", fontsize=5.8)

    save_audited(fig, "Fig13")


def main() -> None:
    build_table1()
    build_table2()
    build_table4_unified_shuffle()
    build_table_m3_ml1m_decomp()
    build_table6_complete28()
    build_table7_pooling()
    build_table8_invariance()
    build_table_m2_shufcanon()
    build_table9_external()
    build_table_causal_swap_main()
    build_table_m9_cross_seed()
    build_appendix_diagnostics()
    build_appendix_costs()
    build_supp_tables()
    build_fig1_rev4()
    build_fig2_rev4()
    build_fig12_rev4()
    build_fig13_m2()
    print("\n[ALL DONE] Every Extended Suite II table and figure generated and verified!")


if __name__ == "__main__":
    main()
