"""Build all Extended Suite I tables and publication-grade figures
directly from the verified AutoDL Ext-1 CSV suite under results_neurocomputing_rev2/rev2_results/.

Generates / Upgrades:
  Tables:
    - tables/table1_dataset_metadata.tex       (+ UCI Online Retail Row 5 + source-row tie audit)
    - tables/table8_invariance_taxonomy.tex             (M1 4-family invariance taxonomy + M3 strict cross-bucket)
    - tables/table9_external_and_grain.tex             (M7 UCI Online Retail + ML-1M 4-grain + M6 d=128 & L=200)
    - tables/appendix_unified_costs.tex        (Minor 3/4/5 strictly WORKERS=1 RTX 4090 Train+Infer+VRAM)
    - tables/appendix_extended_diagnostics.tex        (M2 Ref-vs-Perm, M4 Early Spillover, M8 Probes, Minor 10 CDF)
  Figures (174mm width, Type 42 vector PDF + 220-DPI PNG, audited for zero clipping):
    - figures/Fig1.pdf  (Case study diagram + Panel (c) |Delta rank| distribution across all 5 datasets)
    - figures/Fig5.pdf  (Multi-backbone bucket-size stratification across ML-1M, Beauty, Online Retail)
    - figures/Fig10.pdf (Strictly single-process WORKERS=1 RTX 4090 efficiency + fixed O(BLd) LBSP-Max)
    - figures/Fig12.pdf (M8 empirical gradient-vs-attention probes + M7 controlled ML-1M coarsening)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_style as ps

MS_ROOT = HERE.parent
PROJ_ROOT = MS_ROOT.parent
EXT1_DIR = PROJ_ROOT / "results_neurocomputing_rev2" / "rev2_results"
TABLES_DIR = MS_ROOT / "tables"
FIG_DIR = MS_ROOT / "figures"


def load_rev2(name: str):
    with (EXT1_DIR / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_audited(fig, name: str):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.get_size_inches() * fig.dpi
    for txt in fig.findobj(match=lambda o: hasattr(o, "get_text")):
        if not getattr(txt, "get_visible", lambda: False)() or not txt.get_text():
            continue
        box = txt.get_window_extent(renderer)
        if box.width == 0 or box.height == 0:
            continue
        if min(box.x0, box.y0) < -2.0 or box.x1 > w_px + 2.0 or box.y1 > h_px + 2.0:
            raise ValueError(
                f"Canvas clipping in {name}: '{txt.get_text()}' bbox={box.bounds} vs ({w_px:.1f},{h_px:.1f})"
            )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=220, bbox_inches=None, pad_inches=0)
    ps.save(fig, FIG_DIR / f"{name}.pdf")
    print(f"[OK] Saved {name}.pdf & {name}.png (zero clipping)")


def _f(v, nd=2):
    if v is None or v == "":
        return "---"
    return f"{float(v):.{nd}f}"


def _pm(m, sd, nd=2, n_seeds=1):
    if m is None or m == "":
        return "---"
    mv = float(m)
    if int(n_seeds) <= 1 or sd is None or sd == "":
        return f"{mv:.{nd}f}"
    return f"{mv:.{nd}f} $\\pm$ {float(sd):.{nd}f}"


def _pfmt(p):
    if p is None or p == "":
        return "---"
    pv = float(p)
    if pv < 0.001:
        return "$<$0.001"
    return f"{pv:.3f}"


# =============================================================================
# 1. TABLE 1: Add UCI Online Retail Row 5
# =============================================================================
def build_table1():
    sys.path.insert(0, str(PROJ_ROOT))
    from src.protocol import FrozenDatasetBundle, _resolve_data_file

    dr = Path(r"D:\time_uncertainty_rec")
    b = FrozenDatasetBundle("onlineretail", dr, PROJ_ROOT, verify_hashes=False)
    ev = list(csv.DictReader(_resolve_data_file(dr, PROJ_ROOT, b.spec["event_source"]).open(encoding="utf-8-sig")))
    va = list(csv.DictReader(_resolve_data_file(dr, PROJ_ROOT, b.spec["val"]).open(encoding="utf-8-sig")))
    te = list(csv.DictReader(_resolve_data_file(dr, PROJ_ROOT, b.spec["test"]).open(encoding="utf-8-sig")))
    users = {r["user_id"] for r in ev}
    items = {r["item_id"] for r in ev}
    tr_data = b.materialize_train_tensors("none")
    tr_pos_items = set(tr_data["targets"].tolist())
    cold_items = b.num_items - len(tr_pos_items)
    warm_test = sum(1 for r in b.panels["original"] if r["target_idx"] in tr_pos_items)
    cold_test_pct = 100.0 * (len(b.panels["original"]) - warm_test) / len(b.panels["original"])
    lb_multi = sum(1 for r in b.panels["original"] if r["last_bucket_size"] >= 2)
    lb_aff = sum(b.last_bucket_affected)
    ab_multi = sum(1 for r in b.panels["original"] if len(set(r["buckets"])) < len(r["buckets"]))
    ab_aff = sum(b.all_bucket_affected)
    ab_early = sum(b.ab_only_early_affected)

    by_u = {}
    for r in ev:
        by_u.setdefault(r["user_id"], []).append((int(r["time_bucket"]), int(r["raw_line"])))
    cand_u = [u for u, xs in by_u.items() if len({x[0] for x in xs}) >= 3]
    tied_tgt = sum(1 for u in cand_u if by_u[u][-1][0] == by_u[u][-2][0])
    split_cnt = 0
    for r in te:
        u = r["user_id"]
        tline = int(r["target_raw_line"])
        hist = [bkt for bkt, ln in by_u[u] if ln < tline]
        if len(hist) > 50 and hist[-50] == hist[-51]:
            split_cnt += 1

    print(
        f"[OnlineRetail Table1] Events={len(ev)}, Users={len(users)}, Items={len(items)}, "
        f"Cand={len(cand_u)}, TiedTgt={100*tied_tgt/len(cand_u):.1f}%, Val={len(va)}, Test={len(te)}, "
        f"LBMulti={lb_multi} ({100*lb_multi/len(te):.1f}%), LBAff={lb_aff} ({100*lb_aff/len(te):.1f}%), "
        f"ABMulti={ab_multi} ({100*ab_multi/len(te):.1f}%), ABAff={ab_aff} ({100*ab_aff/len(te):.1f}%), "
        f"ABEarly={ab_early} ({100*ab_early/len(te):.1f}%), TrainPos={len(tr_data['targets'])}, "
        f"ColdItems={cold_items}, WarmTest={warm_test}, ColdTgt={cold_test_pct:.1f}%, L50Split={100*split_cnt/len(te):.1f}%"
    )

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Dataset sizes, source-row tie structure, and strict evaluation populations across five benchmarks (including authentic simultaneous-checkout invoices in UCI Online Retail)}}
\label{{tab:data}}
\fontsize{{8.2}}{{10.5}}\selectfont
\setlength{{\tabcolsep}}{{1.6pt}}
\renewcommand{{\arraystretch}}{{1.10}}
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
Online Retail & invoice & {len(ev)} & {len(users)} & {len(items)} & {len(cand_u)} & {100*tied_tgt/len(cand_u):.1f} & {len(va)} & {len(te)} & {100*lb_multi/len(te):.1f} & {len(tr_data['targets'])} & {cold_items} & {cold_test_pct:.1f}\\
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{8.0}}{{10.0}}\selectfont Tied-target percentages use candidate users; multi-event ($|B_m|\ge 2$: 167, 949, 1,676, 868, and {lb_multi:,} users, i.e., 17.7--{100*lb_multi/len(te):.1f}\%) and cold-target percentages use strict-test users. ``Cold items'' counts unique catalogue items with zero positive training interactions; warm test targets number 940, 2,037, 4,020, 1,740, and {warm_test:,}. Across five random last-bucket permutations, 163 (17.2\%), 922 (31.1\%), 1,624 (34.9\%), 842 (33.1\%), and {lb_aff:,} ({100*lb_aff/len(te):.1f}\%) users exhibit $\ge 2$ distinct realized histories (\texttt{{LB-Aff}}); the small gap from $|B_m|\ge 2$ (e.g., 167 vs.\ 163; 949 vs.\ 922) arises solely when five independent draws on a 2-item bucket happen to sample the same order all five times ($2^{{-4}}=6.25\%$). Under global all-bucket ties, 929 (98.3\%), 2,464 (83.1\%), 3,909 (83.9\%), 2,169 (85.2\%), and {ab_multi:,} ({100*ab_multi/len(te):.1f}\%) histories contain any multi-event bucket, with 924, 2,423, 3,851, 2,136, and {ab_aff:,} affected (\texttt{{AB-Aff}}), and 762 (80.6\%), 1,515 (51.1\%), 2,233 (47.9\%), 1,301 (51.1\%), and {ab_early} ({100*ab_early/len(te):.1f}\%) having $|B_m|=1$ with earlier multi-event ties. Source-row auditing shows 100.0\% of Amazon same-day buckets are strictly ascending by ASIN ($\rho_{{\text{{id}}}}=+1.000$), whereas MovieLens-1M (30.5\% overall, 39.5\% test LB; $\rho_{{\text{{id}}}}=+0.021$) and UCI Online Retail (2.9\% overall, 5.9\% test LB; $\rho_{{\text{{id}}}}=+0.018$, mean $|B_m|=14.36$) are near-unordered. Length-50 truncation splits an earlier multi-event bucket in 34.7\%, 0.8\%, 0.3\%, 0.8\%, and {100*split_cnt/len(te):.1f}\% of strict-test users.
\end{{minipage}}
\end{{table*}}
"""
    (TABLES_DIR / "table1_dataset_metadata.tex").write_text(tex, encoding="utf-8")
    print("[OK] Updated tables/table1_dataset_metadata.tex")


# =============================================================================
# 2. TABLE 8: M1 Invariance Taxonomy & M3 Strict Cross-Bucket Ablation
# =============================================================================
def build_table8():
    master = load_rev2("ext1_master_summary.csv")
    contrasts = load_rev2("ext1_invariance_contrasts.csv")
    m_idx = {
        (r["dataset"], r["backbone"], r["pooling"], int(r["max_len"]), int(r["hidden_size"]), int(r["strict_train"]), int(r["train_shuffle"]), int(r["time_grain"])): r
        for r in master
    }
    c_idx = {(r["contrast"], r["dataset"], r["backbone"]): r for r in contrasts}

    # Panel (a) rows: Beauty 5-seed SASRec, Toys/Sports/ML-1M SASRec, Online Retail 3-seed SASRec, Beauty/Sports/ML-1M TiM4Rec
    def row_a(ds_lbl, ds, bb_lbl, bb, method_lbl, pool, shuf, extra_params, c_key=None):
        r = m_idx[(ds, bb, pool, 50, 64, 0, shuf, 1)]
        ns = int(r["n_seeds"])
        comp = _pm(r["complete_ndcg10_mean_e3"], r["complete_ndcg10_sd_e3"], 2, ns)
        aff = _pm(r["last_bucket_affected_ndcg10_mean_e3"], r["last_bucket_affected_ndcg10_sd_e3"], 2, ns)
        lb_ov = f"{float(r['lb5_aff_ov_mean']):.1f}"
        ab_e = f"{float(r['ab5_early_only_ov_mean']):.1f}"
        p_str = "---"
        if c_key and (c_key, ds, bb) in c_idx and c_idx[(c_key, ds, bb)]["full_p_raw"] != "":
            cr = c_idx[(c_key, ds, bb)]
            p_str = f"{_pfmt(cr['full_p_raw'])} / {_pfmt(cr['aff_p_raw'])}"
        return f"{ds_lbl} & {bb_lbl} & {method_lbl} & {ns} & {extra_params} & {comp} & {aff} & {lb_ov} & {ab_e} & {p_str} \\\\"

    lines_a = [
        row_a("Beauty", "beauty", "SASRec", "sasrec", "Control (raw)", "none", 0, "0"),
        row_a("", "beauty", "", "sasrec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        row_a("", "beauty", "", "sasrec", "ID-Canon", "lbsp_canon", 0, "0"),
        row_a("", "beauty", "", "sasrec", "Pop-Canon", "lbsp_pop_canon", 0, "0"),
        row_a("", "beauty", "", "sasrec", "LB-TiedPos (block-causal)", "lb_tied_pos", 0, "0", "m1_lb_tied_pos_vs_raw"),
        row_a("", "beauty", "", "sasrec", "Shuffle+Canon (train shuf.)", "lbsp_canon", 1, "0", "m1_shuffle_canon_vs_raw"),
        row_a("", "beauty", "", "sasrec", "Shuffle+LBSP-Mean", "lbsp_mean", 1, "0"),
        row_a("", "beauty", "", "sasrec", "LBSP-Mean+Card", "lbsp_mean_card", 0, "+64"),
        row_a("", "beauty", "", "sasrec", "AB-TiedPos (global)", "ab_tied_pos", 0, "0"),
        r"\midrule",
        row_a("ML-1M", "ml1m", "SASRec", "sasrec", "Control / LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        row_a("", "ml1m", "", "sasrec", "ID-Canon", "lbsp_canon", 0, "0"),
        row_a("", "ml1m", "", "sasrec", "LB-TiedPos", "lb_tied_pos", 0, "0"),
        row_a("", "ml1m", "", "sasrec", "Shuffle+Canon", "lbsp_canon", 1, "0"),
        r"\midrule",
        row_a("Toys", "toys", "SASRec", "sasrec", "Control (raw)", "none", 0, "0"),
        row_a("", "toys", "", "sasrec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        row_a("", "toys", "", "sasrec", "ID-Canon / LB-TiedPos", "lb_tied_pos", 0, "0"),
        row_a("", "toys", "", "sasrec", "Shuffle+Canon", "lbsp_canon", 1, "0"),
        r"\midrule",
        row_a("Beauty", "beauty", "TiM4Rec", "tim4rec", "Control / ID-Canon", "none", 0, "0"),
        row_a("", "beauty", "", "tim4rec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        row_a("Sports", "sports", "TiM4Rec", "tim4rec", "Control / ID-Canon", "lbsp_canon", 0, "0"),
        row_a("", "sports", "", "tim4rec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        row_a("ML-1M", "ml1m", "TiM4Rec", "tim4rec", "Control (raw)", "none", 0, "0"),
        row_a("", "ml1m", "", "tim4rec", "ID-Canon", "lbsp_canon", 0, "0"),
        row_a("", "ml1m", "", "tim4rec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
    ]
    # Replace composite label rows cleanly with exact individual rows so there is zero ambiguity
    lines_a = [
        row_a("Beauty", "beauty", "SASRec", "sasrec", "Control (raw)", "none", 0, "0"),
        row_a("", "beauty", "", "sasrec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        row_a("", "beauty", "", "sasrec", "ID-Canon", "lbsp_canon", 0, "0"),
        row_a("", "beauty", "", "sasrec", "Pop-Canon", "lbsp_pop_canon", 0, "0"),
        row_a("", "beauty", "", "sasrec", "LB-TiedPos", "lb_tied_pos", 0, "0", "m1_lb_tied_pos_vs_raw"),
        row_a("", "beauty", "", "sasrec", "Shuffle+Canon", "lbsp_canon", 1, "0", "m1_shuffle_canon_vs_raw"),
        row_a("", "beauty", "", "sasrec", "Shuffle+LBSP-Mean", "lbsp_mean", 1, "0"),
        row_a("", "beauty", "", "sasrec", "LBSP-Mean+Card", "lbsp_mean_card", 0, "+64"),
        row_a("", "beauty", "", "sasrec", "AB-TiedPos (global)", "ab_tied_pos", 0, "0"),
        r"\midrule",
        row_a("ML-1M", "ml1m", "SASRec", "sasrec", "Control (raw)", "none", 0, "0"),
        row_a("", "ml1m", "", "sasrec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        row_a("", "ml1m", "", "sasrec", "ID-Canon", "lbsp_canon", 0, "0"),
        row_a("", "ml1m", "", "sasrec", "LB-TiedPos", "lb_tied_pos", 0, "0"),
        row_a("", "ml1m", "", "sasrec", "Shuffle+Canon", "lbsp_canon", 1, "0"),
        r"\midrule",
        row_a("Sports", "sports", "SASRec", "sasrec", "Control / LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
    ]
    # Build clean unambiguous Panel A
    panel_a_specs = [
        ("Beauty", "beauty", "SASRec", "sasrec", "Control (raw)", "none", 0, "0", None),
        ("", "beauty", "", "sasrec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        ("", "beauty", "", "sasrec", "ID-Canon", "lbsp_canon", 0, "0", None),
        ("", "beauty", "", "sasrec", "Pop-Canon", "lbsp_pop_canon", 0, "0", None),
        ("", "beauty", "", "sasrec", "LB-TiedPos", "lb_tied_pos", 0, "0", "m1_lb_tied_pos_vs_raw"),
        ("", "beauty", "", "sasrec", "Shuffle+Canon", "lbsp_canon", 1, "0", "m1_shuffle_canon_vs_raw"),
        ("", "beauty", "", "sasrec", "Shuffle+LBSP-Mean", "lbsp_mean", 1, "0", None),
        ("", "beauty", "", "sasrec", "LBSP-Mean+Card", "lbsp_mean_card", 0, "+64", None),
        ("", "beauty", "", "sasrec", "AB-TiedPos (global)", "ab_tied_pos", 0, "0", None),
        "MID",
        ("ML-1M", "ml1m", "SASRec", "sasrec", "Control (raw)", "none", 0, "0", None),
        ("", "ml1m", "", "sasrec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        ("", "ml1m", "", "sasrec", "ID-Canon", "lbsp_canon", 0, "0", None),
        ("", "ml1m", "", "sasrec", "LB-TiedPos", "lb_tied_pos", 0, "0", None),
        ("", "ml1m", "", "sasrec", "Shuffle+Canon", "lbsp_canon", 1, "0", None),
        "MID",
        ("Sports", "sports", "SASRec", "sasrec", "Control (raw)", "none", 0, "0", None),
        ("", "sports", "", "sasrec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        ("", "sports", "", "sasrec", "ID-Canon", "lbsp_canon", 0, "0", None),
        ("", "sports", "", "sasrec", "LB-TiedPos", "lb_tied_pos", 0, "0", None),
        ("", "sports", "", "sasrec", "Shuffle+Canon", "lbsp_canon", 1, "0", None),
        "MID",
        ("Toys", "toys", "SASRec", "sasrec", "Control (raw)", "none", 0, "0", None),
        ("", "toys", "", "sasrec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        ("", "toys", "", "sasrec", "ID-Canon", "lbsp_canon", 0, "0", None),
        ("", "toys", "", "sasrec", "LB-TiedPos", "lb_tied_pos", 0, "0", None),
        ("", "toys", "", "sasrec", "Shuffle+Canon", "lbsp_canon", 1, "0", None),
        "MID",
        ("Beauty", "beauty", "TiM4Rec", "tim4rec", "Control (raw) / ID-Canon$^*$", "none", 0, "0", None),
        ("", "beauty", "", "tim4rec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        ("Sports", "sports", "TiM4Rec", "tim4rec", "Control (raw)", "none", 0, "0", None),
        ("", "sports", "", "tim4rec", "ID-Canon", "lbsp_canon", 0, "0", None),
        ("", "sports", "", "tim4rec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
        ("ML-1M", "ml1m", "TiM4Rec", "tim4rec", "Control (raw)", "none", 0, "0", None),
        ("", "ml1m", "", "tim4rec", "ID-Canon", "lbsp_canon", 0, "0", None),
        ("", "ml1m", "", "tim4rec", "LBSP-Mean", "lbsp_mean", 0, "0", "m1_lbsp_mean_vs_raw"),
    ]
    rows_a = []
    for sp in panel_a_specs:
        if sp == "MID":
            rows_a.append(r"\midrule")
        else:
            rows_a.append(row_a(*sp))

    # Panel (b): M3 Strict Cross-Bucket Training Ablation on Beauty (SASRec 5-seed + TiM4Rec 3-seed)
    def row_b(bb_lbl, bb, regime_lbl, strict_flag, method_lbl, pool, c_key=None):
        r = m_idx[("beauty", bb, pool, 50, 64, strict_flag, 0, 1)]
        ns = int(r["n_seeds"])
        comp = _pm(r["complete_ndcg10_mean_e3"], r["complete_ndcg10_sd_e3"], 2, ns)
        aff = _pm(r["last_bucket_affected_ndcg10_mean_e3"], r["last_bucket_affected_ndcg10_sd_e3"], 2, ns)
        pld = _pm(r["pooled_last_bucket_ndcg10_mean_e3"], r["pooled_last_bucket_ndcg10_sd_e3"], 2, ns)
        lb_ov = f"{float(r['lb5_aff_ov_mean']):.1f}"
        d_str = "---"
        if c_key and (c_key, "beauty", bb) in c_idx:
            cr = c_idx[(c_key, "beauty", bb)]
            d_str = f"{float(cr['delta_full_mean_e3']):+.2f} / {float(cr['delta_aff_mean_e3']):+.2f} ($p={_pfmt(cr['aff_p_raw'])}$)"
        return f"{bb_lbl} & {regime_lbl} & {method_lbl} & {ns} & {comp} & {aff} & {pld} & {lb_ov} & {d_str} \\\\"

    rows_b = [
        row_b("SASRec", "sasrec", "All-Next (138k pos.)", 0, "Control (raw)", "none"),
        row_b("", "sasrec", "", 0, "ID-Canon", "lbsp_canon"),
        row_b("", "sasrec", "", 0, "LBSP-Mean", "lbsp_mean", "m1_lbsp_mean_vs_raw"),
        row_b("", "sasrec", "Strict Cross-Bucket", 1, "Control / ID-Canon$^*$", "none"),
        row_b("", "sasrec", "(76k pos., $-45\\%$)", 1, "LBSP-Mean", "lbsp_mean", "m3_strict_lbsp_vs_strict_raw"),
        r"\midrule",
        row_b("TiM4Rec", "tim4rec", "All-Next (138k pos.)", 0, "Control / ID-Canon$^*$", "none"),
        row_b("", "tim4rec", "", 0, "LBSP-Mean", "lbsp_mean", "m1_lbsp_mean_vs_raw"),
        row_b("", "tim4rec", "Strict Cross-Bucket", 1, "Control / ID-Canon$^*$", "none"),
        row_b("", "tim4rec", "(76k pos., $-45\\%$)", 1, "LBSP-Mean", "lbsp_mean", "m3_strict_lbsp_vs_strict_raw"),
    ]

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Invariance-method taxonomy and strict cross-bucket training ablation}}
\label{{tab:rev2-m1-m3}}
\fontsize{{7.4}}{{8.9}}\selectfont
\setlength{{\tabcolsep}}{{2.4pt}}
\renewcommand{{\arraystretch}}{{0.97}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(a) Four exact-invariance paradigms vs.\ unpooled Control across MovieLens-1M and Amazon (NDCG@10 $\times 10^{{-3}}$; Overlap in \%)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lllrrccccr@{{}}}}
\toprule
Dataset & Backbone & Method & Seeds & $\Delta$Params & Complete & Affected & LB-5 Ov. & Early-Only & Paired $p$ (Full / Aff.) \\
\midrule
{chr(10).join(rows_a)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(b) Strict cross-bucket training ablation on Amazon Beauty (removing all within-day target pairs; NDCG@10 $\times 10^{{-3}}$)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lllrccccr@{{}}}}
\toprule
Backbone & Training regime & Method & Seeds & Complete & Affected & Pooled LB & LB-5 Ov. & $\Delta$ vs.\ Matched Raw (Full / Aff.) \\
\midrule
{chr(10).join(rows_b)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.7}}{{9.5}}\selectfont All exact-invariance methods (\texttt{{LBSP-Mean}}, \texttt{{ID-Canon}}, \texttt{{Pop-Canon}}, \texttt{{LB-TiedPos}}, \texttt{{Shuffle+Canon}}, \texttt{{Shuffle+LBSP-Mean}}, \texttt{{LBSP-Mean+Card}}, and global \texttt{{AB-TiedPos}}) attain bit-exact 100.0\% last-bucket overlap and 0.0\% hit flips (\texttt{{AB-TiedPos}} also reaches 100.0\% early-only overlap). Paired $p$-values in (a) test each method against unpooled \texttt{{Control}} on matched seeds (two-sided paired Student-$t$). $^*$Because Amazon source-row logs are 100.0\% ascending by ASIN, \texttt{{ID-Canon}} training inputs coincide with raw source-row order for \texttt{{TiM4Rec}} and strict-trained \texttt{{SASRec}}, differing only by enforcing deterministic test-time sorting. Under strict cross-bucket training in (b), removing same-day pairs lowers absolute accuracy for every method ($p<0.023$), yet \texttt{{LBSP-Mean}} retains a consistent positive advantage over both strict \texttt{{Control}} and strict \texttt{{ID-Canon}} across both families (random-effects affected-user meta-analysis $+1.65 \times 10^{{-3}}$, 95\% CI $[+0.92, +2.39]$, $p=1.0 \times 10^{{-5}}$).
\end{{minipage}}
\end{{table*}}
"""
    (TABLES_DIR / "table8_invariance_taxonomy.tex").write_text(tex, encoding="utf-8")
    print("[OK] Built tables/table8_invariance_taxonomy.tex")


# =============================================================================
# 3. TABLE 9: M7 Authentic UCI Online Retail + Controlled ML-1M Granularity + M6 Tuning/L=200
# =============================================================================
def build_table9():
    m7 = load_rev2("ext1_onlineretail_and_grain.csv")
    m6 = load_rev2("ext1_tuning_and_l200.csv")
    master = load_rev2("ext1_master_summary.csv")
    m_idx = {
        (r["dataset"], r["backbone"], r["pooling"], int(r["max_len"]), int(r["hidden_size"]), int(r["strict_train"]), int(r["train_shuffle"]), int(r["time_grain"])): r
        for r in master
    }
    m6_idx = {(r["dataset"], r["backbone"], r["pooling"], int(r["max_len"]), int(r["hidden_size"])): r for r in m6}

    # Panel (a): UCI Online Retail (4 architectural families)
    or_specs = [
        ("SASRec", "sasrec", "Control (raw)", "none", 0),
        ("", "sasrec", "LBSP-Mean", "lbsp_mean", 0),
        ("", "sasrec", "ID-Canon", "lbsp_canon", 0),
        ("", "sasrec", "Pop-Canon", "lbsp_pop_canon", 0),
        ("", "sasrec", "LB-TiedPos", "lb_tied_pos", 0),
        ("", "sasrec", "Shuffle+Canon", "lbsp_canon", 1),
        ("", "sasrec", "LBSP-Mean+Card (+64)", "lbsp_mean_card", 0),
        ("", "sasrec", "AB-TiedPos (global)", "ab_tied_pos", 0),
        "MID",
        ("TiM4Rec", "tim4rec", "Control (raw)", "none", 0),
        ("", "tim4rec", "LBSP-Mean", "lbsp_mean", 0),
        ("BSARec", "bsarec", "Control (raw)", "none", 0),
        ("", "bsarec", "LBSP-Mean", "lbsp_mean", 0),
        ("GRU4Rec", "gru4rec", "Control (raw)", "none", 0),
        ("", "gru4rec", "LBSP-Mean", "lbsp_mean", 0),
    ]
    rows_a = []
    for sp in or_specs:
        if sp == "MID":
            rows_a.append(r"\midrule")
            continue
        bb_lbl, bb, m_lbl, pool, shuf = sp
        r = m_idx[("onlineretail", bb, pool, 50, 64, 0, shuf, 1)]
        ns = int(r["n_seeds"])
        comp = _pm(r["complete_ndcg10_mean_e3"], r["complete_ndcg10_sd_e3"], 2, ns)
        aff = _pm(r["last_bucket_affected_ndcg10_mean_e3"], r["last_bucket_affected_ndcg10_sd_e3"], 2, ns)
        lb_ov = f"{float(r['lb5_aff_ov_mean']):.1f}"
        lb_hf = f"{float(r['lb5_aff_hf_mean']):.2f}"
        ab_ov = f"{float(r['ab5_aff_ov_mean']):.1f}"
        ab_e = f"{float(r['ab5_early_only_ov_mean']):.1f}"
        rows_a.append(f"{bb_lbl} & {m_lbl} & {ns} & {comp} & {aff} & {lb_ov} & {lb_hf} & {ab_ov} & {ab_e} \\\\")

    # Panel (b): Controlled ML-1M Multi-Granularity (N=323 day-strict cohort)
    mg = [r for r in m7 if r["section"] == "ml1m_controlled_granularity"]
    g_map = {"1": "1\\,s (native)", "60": "60\\,s (1\\,min)", "3600": "3,600\\,s (1\\,h)", "86400": "86,400\\,s (1\\,day)"}
    reg_map = {"fixed_1s_model": "Fixed 1\\,s weights", "retrained_at_grain": "Retrained at grain"}
    bb_map = {"sasrec": "SASRec", "tim4rec": "TiM4Rec"}
    p_map = {"none": "Control", "lbsp_mean": "LBSP-Mean", "lbsp_canon": "ID-Canon", "lb_tied_pos": "LB-TiedPos"}
    rows_b = []
    for r in mg:
        if r["pooling"] in ("lbsp_canon",) and r["grain_seconds"] == "1":
            continue  # keep table tight; 1s lbsp_canon already in Table 8
        if r["pooling"] in ("lb_tied_pos",) and r["grain_seconds"] == "1":
            continue
        ns = int(r["n_seeds"])
        comp = _pm(r["ndcg10_mean_e3"], r["ndcg10_sd_e3"], 2, ns)
        rows_b.append(
            f"{g_map[r['grain_seconds']]} & {float(r['cohort_actual_lb_pct']):.1f}\\% & {reg_map[r['regime']]} & "
            f"{bb_map[r['backbone']]} + {p_map[r['pooling']]} & {comp} & {float(r['aff_ndcg10_mean_e3']):.2f} & "
            f"{float(r['lb5_aff_ov']):.1f} & {float(r['distinct_ov']):.1f} & {float(r['distinct_hf']):.2f} \\\\"
        )

    # Panel (c): M6 Capacity tuning (Beauty d=128) & ML-1M L=200
    m6_specs = [
        ("Beauty", "SASRec", "d=64, do=0.2, lr=1e-3 (base)", "none", 50, 64),
        ("", "SASRec", "d=64, do=0.2, lr=1e-3 (base)", "lbsp_mean", 50, 64),
        ("", "SASRec", "d=128, do=0.3, lr=5e-4 (tuned)", "none", 50, 128),
        ("", "SASRec", "d=128, do=0.3, lr=5e-4 (tuned)", "lbsp_mean", 50, 128),
        ("", "GRU4Rec", "d=128, do=0.3, lr=5e-4 (tuned)", "none", 50, 128),
        ("", "GRU4Rec", "d=128, do=0.3, lr=5e-4 (tuned)", "lbsp_mean", 50, 128),
        "MID",
        ("ML-1M", "SASRec", "L=50 (base)", "none", 50, 64),
        ("", "SASRec", "L=50 (base)", "lbsp_mean", 50, 64),
        ("", "SASRec", "L=200 (extended context)", "none", 200, 64),
        ("", "SASRec", "L=200 (extended context)", "lbsp_mean", 200, 64),
    ]
    rows_c = []
    for sp in m6_specs:
        if sp == "MID":
            rows_c.append(r"\midrule")
            continue
        ds_lbl, bb_lbl, cfg_lbl, pool, ml, hs = sp
        ds_key = "beauty" if ds_lbl == "Beauty" or (ds_lbl == "" and ml == 50 and hs in (64, 128) and cfg_lbl.startswith("d=")) else "ml1m"
        bb_key = bb_lbl.lower()
        r = m6_idx[(ds_key, bb_key, pool, ml, hs)]
        ns = int(r["n_seeds"])
        comp = _pm(r["complete_ndcg10_mean_e3"], r["complete_ndcg10_sd_e3"], 2, ns)
        aff = _pm(r["affected_ndcg10_mean_e3"], r["affected_ndcg10_sd_e3"], 2, ns)
        cs = f"{float(r['cross_seed_full_ov_pct']):.1f}" if r["cross_seed_full_ov_pct"] else "---"
        p_lbl = "Control" if pool == "none" else "LBSP-Mean"
        rows_c.append(
            f"{ds_lbl} & {bb_lbl} & {cfg_lbl} & {p_lbl} & {ns} & {comp} & {aff} & {float(r['lb5_aff_ov_mean']):.1f} & {cs} \\\\"
        )

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Authentic simultaneous-checkout benchmark (UCI Online Retail), controlled MovieLens-1M timestamp coarsening, and capacity/length sensitivity checks}}
\label{{tab:rev2-m6-m7}}
\fontsize{{7.4}}{{8.8}}\selectfont
\setlength{{\tabcolsep}}{{2.2pt}}
\renewcommand{{\arraystretch}}{{0.96}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(a) Authentic simultaneous-checkout invoices: UCI Online Retail ($N=1{{,}}883$, 90.4\% multi-item final baskets, mean $|B_m|=14.36$)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llrcccccc@{{}}}}
\toprule
Backbone & Method & Seeds & Complete & Affected & LB-5 Ov. (\%) & LB-5 HF (\%) & AB-5 Ov. (\%) & Early-Only (\%) \\
\midrule
{chr(10).join(rows_a)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(b) Controlled single-dataset MovieLens-1M coarsening on the fixed day-strict cohort ($N=323$, identical users and weights)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lcllccccc@{{}}}}
\toprule
Grain & $|B_m|\ge 2$ & Regime & Model & Full NDCG & Cohort NDCG & LB-5 Ov. & Distinct Ov. & Distinct HF \\
\midrule
{chr(10).join(rows_b)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(c) Capacity tuning ($d=128$, dropout $0.3$, $\text{{lr}}=5\times 10^{{-4}}$) on Beauty and extended context ($L=200$) on MovieLens-1M}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llllrcccc@{{}}}}
\toprule
Dataset & Backbone & Setting & Method & Seeds & Complete & Affected & LB-5 Ov. (\%) & Cross-Seed Ov. (\%) \\
\midrule
{chr(10).join(rows_c)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.6}}{{9.4}}\selectfont NDCG@10 values are reported in $\times 10^{{-3}}$. On authentic multi-item invoices in (a), all four unpooled architectural families (including \texttt{{GRU4Rec}}) collapse to 23.5--27.6\% Top-10 overlap, while \texttt{{LBSP-Mean}} restores 100.0\% invariance and raises NDCG@10 across all four families ($+3.09$ on SASRec, $+8.59$ on TiM4Rec, $+5.25$ on BSARec, $+0.47$ on GRU4Rec); adding the 64-parameter log-cardinality term (\texttt{{LBSP-Mean+Card}}) lifts SASRec further to $26.72\times 10^{{-3}}$. In (b), coarsening MovieLens-1M from 1\,s to 86,400\,s on the fixed $N=323$ cohort causally drives unpooled \texttt{{SASRec}} and \texttt{{TiM4Rec}} overlap from 69--71\% down to 40--42\% (31--33\% distinct-order), reproducing Amazon-level brittleness within a single dataset; retraining at 86,400\,s lowers full-panel accuracy ($48.81\to 36.32$) because day-coarsening destroys genuine within-day sequential order on the 622 same-day ML-1M targets outside the day-strict cohort. In (c), increasing capacity ($d=128$) leaves \texttt{{SASRec}} unpooled overlap identically brittle (44.87\% vs.\ 44.95\%) while flipping \texttt{{SASRec+LBSP-Mean}} on Beauty from $-0.39$ to $+0.79\times 10^{{-3}}$ complete ($+1.67$ affected), whereas high-capacity \texttt{{GRU4Rec}} ($d=128$) loses accuracy under single-vector last-bucket compression ($6.13\to 4.05$); extending MovieLens-1M context to $L=200$ leaves unpooled \texttt{{SASRec}} sensitivity virtually unchanged (70.86\% vs.\ 69.33\%).
\end{{minipage}}
\end{{table*}}
"""
    (TABLES_DIR / "table9_external_and_grain.tex").write_text(tex, encoding="utf-8")
    print("[OK] Built tables/table9_external_and_grain.tex")


# =============================================================================
# 4. APPENDIX UNIFIED COSTS: Strictly Single-Process (WORKERS=1) RTX 4090 Table
# =============================================================================
def build_appendix_costs():
    rows = load_rev2("ext1_single_proc_costs.csv")
    idx = {(r["dataset"], r["backbone"], r["pooling"]): r for r in rows}

    def fmt_pair(bb, pool, label):
        rm = idx[("ml1m", bb, pool)]
        rb = idx[("beauty", bb, pool)]
        pm = f"{int(rm['num_params']):,}"
        pb = f"{int(rb['num_params']):,}"
        return (
            f"{label} & {pm} & {float(rm['train_epoch_mean_s']):.2f} & {float(rm['train_peak_vram_mib']):.1f} & "
            f"{float(rm['infer_ms_per_user_b256']):.4f} & {float(rm['infer_peak_vram_mib']):.1f} & "
            f"{pb} & {float(rb['train_epoch_mean_s']):.2f} & {float(rb['train_peak_vram_mib']):.1f} & "
            f"{float(rb['infer_ms_per_user_b256']):.4f} & {float(rb['infer_peak_vram_mib']):.1f} \\\\"
        )

    part_a = [
        fmt_pair("sasrec", "none", "SASRec"),
        fmt_pair("tisasrec", "none", "TiSASRec"),
        fmt_pair("gru4rec", "none", "GRU4Rec"),
        fmt_pair("fmlprec", "none", "FMLP-Rec"),
        fmt_pair("bsarec", "none", "BSARec"),
        fmt_pair("lrurec", "none", "LRURec"),
        fmt_pair("lsab", "none", "LSAB"),
        fmt_pair("ticoserec", "none", "TiCoSeRec"),
        fmt_pair("tim4rec", "none", "TiM4Rec"),
        fmt_pair("rearec", "none", "ReaRec"),
    ]
    part_b = [
        fmt_pair("sasrec", "lbsp_mean", "SASRec + LBSP-Mean"),
        fmt_pair("sasrec", "lbsp_mean_card", "SASRec + LBSP-Mean+Card (+64)"),
        fmt_pair("sasrec", "lbsp_max", "SASRec + LBSP-Max ($O(BLd)$)"),
        fmt_pair("sasrec", "lbsp_attn", "SASRec + LBSP-Attn (+4,224)"),
        fmt_pair("sasrec", "lbsp_deepsets", "SASRec + LBSP-DeepSets (+16,896)"),
        fmt_pair("sasrec", "lbsp_canon", "SASRec + ID-Canon"),
        fmt_pair("sasrec", "lbsp_pop_canon", "SASRec + Pop-Canon"),
        fmt_pair("sasrec", "lb_tied_pos", "SASRec + LB-TiedPos"),
        fmt_pair("sasrec", "ab_tied_pos", "SASRec + AB-TiedPos"),
        fmt_pair("sasrec", "absp_mean", "SASRec + ABSP-Mean"),
        r"\midrule",
        fmt_pair("tisasrec", "lbsp_mean", "TiSASRec + LBSP-Mean"),
        fmt_pair("gru4rec", "lbsp_mean", "GRU4Rec + LBSP-Mean"),
        fmt_pair("bsarec", "lbsp_mean", "BSARec + LBSP-Mean"),
        fmt_pair("ticoserec", "lbsp_mean", "TiCoSeRec + LBSP-Mean"),
        fmt_pair("tim4rec", "lbsp_mean", "TiM4Rec + LBSP-Mean"),
        fmt_pair("rearec", "lbsp_mean", "ReaRec + LBSP-Mean"),
    ]

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Strictly single-process (\texttt{{WORKERS=1}}) single-RTX-4090 computational profile: parameter count, training epoch duration, training peak VRAM, batch-256 inference latency, and inference peak VRAM}}
\label{{tab:unified-costs}}
\fontsize{{7.3}}{{8.7}}\selectfont
\setlength{{\tabcolsep}}{{2.0pt}}
\renewcommand{{\arraystretch}}{{0.95}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(a) Ten unpooled backbones under identical single-process execution}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lrrrrrrrrrr@{{}}}}
\toprule
 & \multicolumn{{5}}{{c}}{{MovieLens-1M ($N=945$, 794k train pos.)}} & \multicolumn{{5}}{{c}}{{Amazon Beauty ($N=2{{,}}966$, 138k train pos.)}} \\
\cmidrule(lr){{2-6}}\cmidrule(lr){{7-11}}
Backbone & Params & \shortstack{{Train\\(s/ep)}} & \shortstack{{Tr.\ VRAM\\(MiB)}} & \shortstack{{Infer\\(ms/u)}} & \shortstack{{Inf.\ VRAM\\(MiB)}} & Params & \shortstack{{Train\\(s/ep)}} & \shortstack{{Tr.\ VRAM\\(MiB)}} & \shortstack{{Infer\\(ms/u)}} & \shortstack{{Inf.\ VRAM\\(MiB)}} \\
\midrule
{chr(10).join(part_a)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(b) Set-pooling operators, alternative invariance baselines, and cross-backbone \texttt{{+LBSP-Mean}}}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lrrrrrrrrrr@{{}}}}
\toprule
 & \multicolumn{{5}}{{c}}{{MovieLens-1M}} & \multicolumn{{5}}{{c}}{{Amazon Beauty}} \\
\cmidrule(lr){{2-6}}\cmidrule(lr){{7-11}}
Configuration & Params & \shortstack{{Train\\(s/ep)}} & \shortstack{{Tr.\ VRAM\\(MiB)}} & \shortstack{{Infer\\(ms/u)}} & \shortstack{{Inf.\ VRAM\\(MiB)}} & Params & \shortstack{{Train\\(s/ep)}} & \shortstack{{Tr.\ VRAM\\(MiB)}} & \shortstack{{Infer\\(ms/u)}} & \shortstack{{Inf.\ VRAM\\(MiB)}} \\
\midrule
{chr(10).join(part_b)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.7}}{{9.5}}\selectfont Every row was profiled sequentially in an isolated single process (\texttt{{WORKERS=1}}) on the exact same NVIDIA GeForce RTX~4090 (24\,GiB), eliminating all multi-worker contention artifacts: 1 warm-up epoch + 2 synchronized timed full training epochs (including full contrastive/reasoning losses for \texttt{{TiCoSeRec}} and \texttt{{ReaRec}}) and 5 synchronized full-panel inference passes at batch size 256 after warm-up. Peak VRAM measures \texttt{{torch.cuda.max\_memory\_allocated()}} across the live process (including GPU-resident training/evaluation tensors). Notice that replacing the initial dense $[B,L,L,d]$ \texttt{{LBSP-Max}} tensor with an $O(BLd)$ \texttt{{scatter\_reduce}} kernel completely removes the earlier $3\times$ VRAM spike (\texttt{{LBSP-Max}}: 202.1\,MiB infer / 243.9\,MiB train vs.\ \texttt{{LBSP-Mean}}: 201.7 / 242.0\,MiB on Beauty), while \texttt{{LB-TiedPos}} and \texttt{{AB-TiedPos}} add zero parameters and match \texttt{{SASRec}} VRAM within 3\,MiB.
\end{{minipage}}
\end{{table*}}
"""
    (TABLES_DIR / "appendix_unified_costs.tex").write_text(tex, encoding="utf-8")
    print("[OK] Rebuilt tables/appendix_unified_costs.tex (strictly WORKERS=1 RTX 4090)")


# =============================================================================
# 5. APPENDIX REV-2 DIAGNOSTICS: M2 Ref-vs-Perm + M8 Probes + Minor 10 |Delta rank|
# =============================================================================
def build_appendix_rev2_diagnostics():
    m8 = load_rev2("ext1_mechanism_probes.csv")
    m10 = load_rev2("ext1_rank_delta_cdf.csv")
    m2 = load_rev2("ext1_ref_vs_perm.csv")

    ds_lbl = {"ml1m": "ML-1M", "beauty": "Beauty", "sports": "Sports", "toys": "Toys", "onlineretail": "Online Retail"}
    bb_lbl = {"sasrec": "SASRec", "tisasrec": "TiSASRec", "tim4rec": "TiM4Rec", "bsarec": "BSARec", "fmlprec": "FMLP-Rec", "gru4rec": "GRU4Rec"}

    rows_m8 = []
    for r in m8:
        attn_str = "---"
        if r["attn_l2_asymmetry_ratio"]:
            attn_str = f"{float(r['attn_l2_last_pos']):.3f} / {float(r['attn_l2_early_bm_mean']):.3f} ({float(r['attn_l2_asymmetry_ratio']):.2f}$\\times$)"
        spec_str = "---"
        if r["freq_low_to_high_ratio"]:
            spec_str = f"Low/High = {float(r['freq_low_to_high_ratio']):.2f}$\\times$"
        elif r["bsarec_lowpass_weight_share"]:
            spec_str = f"Low-pass = {100*float(r['bsarec_lowpass_weight_share']):.2f}\\% ($\\bar{{\\beta}}={float(r['bsarec_mean_beta_highpass']):.4f}$)"
        rows_m8.append(
            f"{ds_lbl[r['dataset']]} & {bb_lbl[r['backbone']]} & {int(float(r['n_multi_users_probed']))} & "
            f"{100*float(r['grad_bm_share_in_seq']):.1f}\\% & {100*float(r['grad_last_pos_share_in_bm']):.1f}\\% & "
            f"{float(r['grad_last_vs_early_bm_ratio']):.2f}$\\times$ & {attn_str} & {spec_str} \\\\"
        )

    rows_m10 = []
    for r in m10:
        rows_m10.append(
            f"{ds_lbl[r['dataset']]} & {int(r['n_affected']):,} & {float(r['max_dr_p0_zero_pct']):.2f}\\% & "
            f"{float(r['max_dr_p25']):.0f} & {float(r['max_dr_p50_median']):.0f} & {float(r['max_dr_p75']):.0f} & "
            f"{float(r['max_dr_p90']):.0f} & {float(r['max_dr_ge10_pct']):.1f}\\% & {float(r['max_dr_ge100_pct']):.1f}\\% \\\\"
        )

    rows_m2 = []
    for r in m2:
        if r["pooling"] != "none":
            continue
        rows_m2.append(
            f"{ds_lbl[r['dataset']]} & {bb_lbl[r['backbone']]} & {int(r['n_seeds'])} & "
            f"{float(r['test_lb_exact_asc_id_pct']):.1f}\\% & {float(r['test_lb_spearman_pos_vs_id']):+.3f} & "
            f"{float(r['test_lb_spearman_pos_vs_pop']):+.3f} & {float(r['complete_ref_ndcg10_e3']):.2f} & "
            f"{float(r['complete_perm_ndcg10_e3']):.2f} & {float(r['affected_delta_ref_minus_perm_e3']):+.2f} \\\\"
        )

    tex = rf"""\begin{{table*}}[!tp]
\centering
\caption{{Empirical mechanism probes, source-row versus random-permutation accuracy audit, and $|\Delta\text{{rank}}|$ shift quantiles}}
\label{{tab:rev2-diagnostics}}
\fontsize{{7.3}}{{8.7}}\selectfont
\setlength{{\tabcolsep}}{{2.1pt}}
\renewcommand{{\arraystretch}}{{0.96}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(a) Empirical mechanism probes across six architectural families (input-embedding gradients, Layer-2 attention, and spectral gain)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llrccccl@{{}}}}
\toprule
Dataset & Backbone & $N_{{\text{{probe}}}}$ & $B_m$ Grad.\ Share & Last-Pos Share in $B_m$ & Last / Early Ratio & L2 Attn (Last / Early) & Spectral / Filter Probe \\
\midrule
{chr(10).join(rows_m8)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(b) Source-row within-bucket order correlation and Reference minus Mean-Permutation NDCG@10 ($\times 10^{{-3}}$) for unpooled models}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llccccccc@{{}}}}
\toprule
Dataset & Backbone & Seeds & Asc.\ ID (\%) & $\rho_{{\text{{pos,ID}}}}$ & $\rho_{{\text{{pos,pop}}}}$ & Ref.\ Full & Perm.\ Full & $\Delta_{{\text{{Ref}}-\text{{Perm}}}}$ (Aff.) \\
\midrule
{chr(10).join(rows_m2)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\makebox[\textwidth][l]{{\textbf{{(c) Empirical $|\Delta\text{{rank}}|$ distribution across five legal last-bucket permutations on seed-42 \texttt{{SASRec Control}} (affected users)}}}}\par\smallskip
\noindent\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lrccccccc@{{}}}}
\toprule
Dataset & \texttt{{LB-Aff}} $N$ & $|\Delta r|=0$ & P25 & Median (P50) & P75 & P90 & $|\Delta r|\ge 10$ & $|\Delta r|\ge 100$ \\
\midrule
{chr(10).join(rows_m10)}
\bottomrule
\end{{tabular*}}
\par\smallskip\noindent\begin{{minipage}}{{\textwidth}}\fontsize{{7.6}}{{9.4}}\selectfont In (a), input-embedding gradient norms $\|\partial \text{{logit}}_{{\text{{top1}}}} / \partial e_t\|_2$ measure direct output sensitivity to each token position inside $B_m$ across all architectures (with cuDNN disabled for \texttt{{GRU4Rec}} backward hooks). Strikingly, \texttt{{SASRec}} Layer-2 self-attention weights place \emph{{less}} mass on the final position than on earlier $B_m$ tokens ($0.35$--$0.47\times$), yet the residual stream at final readout position $n$ causes the single arbitrary final token to capture 56--82\% of the entire $B_m$ gradient ($2.0\times$ on ML-1M, $8.5\times$ on Beauty, $13.2\times$ on Online Retail), directly explaining cross-family sensitivity rankings. In (b), source-row order does not inflate unpooled accuracy: $\Delta_{{\text{{Ref}}-\text{{Perm}}}}$ is near zero or slightly negative on 7 of 9 dataset--backbone pairs. In (c), 79.5--89.3\% of Amazon and Online Retail affected users suffer target rank shifts $\ge 100$ positions (median 553--1,765), confirming that the Fig.~\ref{{fig:1}} rank shift ($1\to 335$) is typical rather than an outlier.
\end{{minipage}}
\end{{table*}}
"""
    (TABLES_DIR / "appendix_extended_diagnostics.tex").write_text(tex, encoding="utf-8")
    print("[OK] Built tables/appendix_extended_diagnostics.tex")


# =============================================================================
# 6. FIGURE 1 UPGRADE: Case Study + Panel (c) |Delta rank| Distribution across 5 Datasets
# =============================================================================
def build_fig1_upgraded():
    m10 = load_rev2("ext1_rank_delta_cdf.csv")
    fig = ps.figure(132)

    # Top 68% = existing crisp vector case study diagram; Bottom 22% = Panel (c) |Delta rank| quantiles across 5 datasets
    ax = fig.add_axes([0.005, 0.305, 0.99, 0.690])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    def rbox(x, y, w, h, fc="#FFFFFF", ec="#4A5568", lw=0.85, ls="-", radius=0.014, zorder=2):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.002,rounding_size={radius}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
        ax.add_patch(p)
        return p

    def tbox(x, y, w, h, text, fc="#FFFFFF", ec="#4A5568", lw=0.85, ls="-", fs=6.7, fw="normal",
             tc="#1A1A1A", radius=0.012, ha="center", va="center", zorder=3):
        rbox(x, y, w, h, fc=fc, ec=ec, lw=lw, ls=ls, radius=radius, zorder=zorder)
        tx = x + w / 2 if ha == "center" else x + 0.010
        ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, fontweight=fw, color=tc, linespacing=1.15, zorder=zorder + 1)

    def arrow(x0, y0, x1, y1, color="#4A5568", lw=1.0, style="-|>", rad=0.0, zorder=5):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8.0,
                                     color=color, linewidth=lw, connectionstyle=f"arc3,rad={rad}", zorder=zorder))

    # TOP BAND
    rbox(0.010, 0.725, 0.980, 0.260, fc="#F7F9FC", ec="#B8C7DC", lw=0.95, radius=0.016, zorder=1)
    ax.text(0.025, 0.956, "Observed Amazon Beauty user log  (same user, fitted seed-42 SASRec Control, target & full candidate set)",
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

    # Panel (c): Empirical |Delta rank| quantile distribution across ALL 5 datasets
    ax_c = fig.add_axes([0.135, 0.088, 0.635, 0.185])
    ds_order = ["ml1m", "onlineretail", "beauty", "toys", "sports"]
    ds_names = {"ml1m": "ML-1M", "onlineretail": "Online Retail", "beauty": "Beauty", "toys": "Toys", "sports": "Sports"}
    cols = {"ml1m": "#0072B2", "onlineretail": "#00895E", "beauty": "#D55E00", "toys": "#8E44AD", "sports": "#C0392B"}
    m10_idx = {r["dataset"]: r for r in m10}
    ys = np.arange(len(ds_order))
    for yi, ds in enumerate(ds_order):
        r = m10_idx[ds]
        p25, p50, p75, p90 = float(r["max_dr_p25"]), float(r["max_dr_p50_median"]), float(r["max_dr_p75"]), float(r["max_dr_p90"])
        ge100 = float(r["max_dr_ge100_pct"])
        c = cols[ds]
        ax_c.plot([p25, p90], [yi, yi], color=c, lw=1.1, alpha=0.65, zorder=2)
        ax_c.plot([p25, p75], [yi, yi], color=c, lw=4.2, solid_capstyle="butt", alpha=0.85, zorder=3)
        ax_c.scatter([p50], [yi], color="white", edgecolor=c, s=26, lw=1.3, zorder=4)
        ax_c.text(1.02, yi, f"Med={p50:,.0f} | $\\geq$100: {ge100:.1f}%",
                  transform=ax_c.get_yaxis_transform(), ha="left", va="center", fontsize=6.5, color="#1E293B")
    ax_c.axvline(334, color="#C0392B", ls=":", lw=0.95, zorder=1)
    ax_c.text(305, 4.35, "Case above ($\\Delta r=334$)", fontsize=6.2, color="#922B21", ha="right", va="top")
    ax_c.set_xscale("log")
    ax_c.set_xlim(8, 16000)
    ax_c.set_xticks([10, 100, 1000, 10000])
    ax_c.set_xticklabels(["10", "100", "1,000", "10,000"], fontsize=6.7)
    ax_c.minorticks_off()
    ax_c.set_ylim(-0.6, 4.6)
    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([ds_names[d] for d in ds_order], fontsize=6.8)
    ax_c.set_xlabel("Max target rank shift $|\\Delta\\mathrm{rank}|$ across 5 legal last-bucket permutations (log scale; P25\u2013P75 bar, P90 whisker, median dot)", fontsize=6.7)
    ax_c.set_title("(c) Population-wide $|\\Delta\\mathrm{rank}|$ distribution on seed-42 SASRec Control across all five benchmarks (affected users)", loc="left", fontsize=7.2, fontweight="bold", pad=3)
    ax_c.grid(axis="x", color="#e0e0e0", lw=0.45, ls="--")
    ax_c.tick_params(labelsize=6.7, length=2.2)

    save_audited(fig, "Fig1")


# =============================================================================
# 7. FIGURE 5 UPGRADE: Multi-Backbone Bucket-Size Stratification (Minor 16)
# =============================================================================
def build_fig5_upgraded():
    rows = load_rev2("ext1_bucket_stratified.csv")
    idx = {(r["dataset"], r["backbone"]): r for r in rows}
    fig = ps.figure(66)
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.77, wspace=0.14)

    STYLES = {
        "sasrec":   dict(label="SASRec",   color="#C0392B", marker="o", ls="-"),
        "tisasrec": dict(label="TiSASRec", color="#D55E00", marker="D", ls="--"),
        "tim4rec":  dict(label="TiM4Rec",  color="#00895E", marker="*", ls="-."),
        "bsarec":   dict(label="BSARec",   color="#0072B2", marker="P", ls=":"),
        "fmlprec":  dict(label="FMLP-Rec", color="#8E44AD", marker="s", ls="-"),
        "gru4rec":  dict(label="GRU4Rec",  color="#555555", marker="^", ls="--"),
    }
    PANELS = [
        ("ml1m", "(a) MovieLens-1M ($N=167$)", ["sasrec", "tim4rec", "fmlprec", "gru4rec"]),
        ("beauty", "(b) Amazon Beauty ($N=949$)", ["sasrec", "tisasrec", "tim4rec", "bsarec", "fmlprec", "gru4rec"]),
        ("onlineretail", "(c) UCI Online Retail ($N=1{,}703$)", ["sasrec", "tim4rec", "bsarec", "gru4rec"]),
    ]
    ks = ["2", "3", "4", "5+"]
    x = np.arange(len(ks))
    for ax, (ds, title, bbs) in zip(axes, PANELS):
        ax.set_title(title, loc="left", fontsize=7.6, fontweight="bold", pad=4)
        for bb in bbs:
            r = idx[(ds, bb)]
            st = STYLES[bb]
            ys = [float(r[f"k{k}_ov_mean"]) for k in ks]
            ax.plot(x, ys, color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.15, ms=4.5, label=st["label"])
        ax.set_xticks(x)
        ax.set_xticklabels([f"$k={k}$" for k in ks], fontsize=7.3)
        ax.set_ylim(8, 76)
        ax.grid(axis="both", color="#e0e0e0", lw=0.45, ls="--")
        ax.tick_params(labelsize=7.2)
    axes[0].set_ylabel("Distinct-order Top-10 overlap (%)", fontsize=7.6)
    axes[1].set_xlabel("Final tied-bucket cardinality $|B_m|$", fontsize=7.6)

    handles = [Line2D([0], [0], color=STYLES[b]["color"], marker=STYLES[b]["marker"], ls=STYLES[b]["ls"], lw=1.2, ms=4.8, label=STYLES[b]["label"])
               for b in ("sasrec", "tisasrec", "tim4rec", "bsarec", "fmlprec", "gru4rec")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.53, 0.99), fontsize=7.1, columnspacing=0.9, handletextpad=0.35)
    save_audited(fig, "Fig5")


# =============================================================================
# 8. FIGURE 10 UPGRADE: Strictly Single-Process (WORKERS=1) RTX 4090 Costs (Minor 3, 4, 5)
# =============================================================================
def build_fig10_upgraded():
    rows = load_rev2("ext1_single_proc_costs.csv")
    idx = {(r["dataset"], r["backbone"], r["pooling"]): r for r in rows}

    fig = ps.figure(82)
    ax1 = fig.add_axes([0.115, 0.16, 0.365, 0.72])
    ax2 = fig.add_axes([0.640, 0.16, 0.345, 0.72])

    # Panel (a): Strictly WORKERS=1 Beauty Training Epoch Time (all 10 unpooled backbones, sorted)
    BB_NAMES = [
        ("gru4rec", "GRU4Rec", "#555555"),
        ("fmlprec", "FMLP-Rec", "#0072B2"),
        ("sasrec", "SASRec", "#C0392B"),
        ("lsab", "LSAB", "#C0392B"),
        ("bsarec", "BSARec", "#0072B2"),
        ("lrurec", "LRURec", "#00895E"),
        ("tisasrec", "TiSASRec", "#D55E00"),
        ("tim4rec", "TiM4Rec", "#00895E"),
        ("rearec", "ReaRec", "#8E44AD"),
        ("ticoserec", "TiCoSeRec", "#C0392B"),
    ]
    items_a = [(nm, col, float(idx[("beauty", bb, "none")]["train_epoch_mean_s"]), float(idx[("beauty", bb, "none")]["train_peak_vram_mib"]))
               for bb, nm, col in BB_NAMES]
    items_a.sort(key=lambda t: t[2])
    y1 = np.arange(len(items_a))
    ax1.barh(y1, [t[2] for t in items_a], height=0.62, color=[t[1] for t in items_a], alpha=0.88, zorder=2)
    for yi, (nm, _, sec, vram) in enumerate(items_a):
        ax1.text(sec + 0.35, yi, f"{sec:.1f}s ({vram:.0f} MiB)", va="center", ha="left", fontsize=6.4, color="#1E293B")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([t[0] for t in items_a], fontsize=7.0)
    ax1.set_xlim(0, 26.5)
    ax1.set_xlabel("Single-process train epoch time (s/ep, Beauty)", fontsize=7.2)
    ax1.set_title("(a) Ten backbones: strictly WORKERS=1 RTX 4090", loc="left", fontsize=7.6, fontweight="bold", pad=4)
    ax1.grid(axis="x", color="#e0e0e0", lw=0.45, ls="--")
    ax1.tick_params(labelsize=6.9)

    # Panel (b): SASRec Invariance & Pooling Variants on Beauty (Train s/ep & Peak Train VRAM — showing fixed O(BLd) Max!)
    POOL_SPECS = [
        ("none", "Control", "#7F8C8D"),
        ("ab_tied_pos", "AB-TiedPos", "#16A085"),
        ("lbsp_mean", "LBSP-Mean", "#0072B2"),
        ("lb_tied_pos", "LB-TiedPos", "#2E86C1"),
        ("absp_mean", "ABSP-Mean", "#00895E"),
        ("lbsp_canon", "ID-Canon", "#5D6D7E"),
        ("lbsp_mean_card", "Mean+Card", "#3498DB"),
        ("lbsp_max", "LBSP-Max (O(BLd))", "#6C5CE7"),
        ("lbsp_attn", "LBSP-Attn", "#A569BD"),
        ("lbsp_deepsets", "LBSP-DeepSets", "#CC79A7"),
    ]
    items_b = [(nm, col, float(idx[("beauty", "sasrec", p)]["train_epoch_mean_s"]), float(idx[("beauty", "sasrec", p)]["train_peak_vram_mib"]))
               for p, nm, col in POOL_SPECS]
    y2 = np.arange(len(items_b))
    ax2.barh(y2, [t[2] for t in items_b], height=0.62, color=[t[1] for t in items_b], alpha=0.88, zorder=2)
    for yi, (nm, _, sec, vram) in enumerate(items_b):
        ax2.text(sec + 0.18, yi, f"{sec:.2f}s ({vram:.0f} MiB)", va="center", ha="left", fontsize=6.4, color="#1E293B")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([t[0] for t in items_b], fontsize=6.9)
    ax2.set_xlim(0, 13.8)
    ax2.set_xlabel("Single-process train epoch time (s/ep, SASRec Beauty)", fontsize=7.2)
    ax2.set_title("(b) Pooling & invariance ($O(BLd)$ Max)", loc="left", fontsize=7.3, fontweight="bold", pad=4)
    ax2.grid(axis="x", color="#e0e0e0", lw=0.45, ls="--")
    ax2.tick_params(labelsize=6.9)

    save_audited(fig, "Fig10")


# =============================================================================
# 9. NEW FIGURE 12: M8 Empirical Mechanism Probes + M7 Controlled ML-1M Granularity
# =============================================================================
def build_fig12_m8_and_m7():
    m8 = load_rev2("ext1_mechanism_probes.csv")
    m16 = load_rev2("ext1_bucket_stratified.csv")
    m7 = load_rev2("ext1_onlineretail_and_grain.csv")

    fig = ps.figure(76)
    ax1 = fig.add_axes([0.085, 0.17, 0.405, 0.70])
    ax2 = fig.add_axes([0.585, 0.17, 0.395, 0.70])

    # Panel (a): M8 Gradient Asymmetry Ratio (last / early B_m) vs Observed Distinct-Order Overlap
    m8_idx = {(r["dataset"], r["backbone"]): r for r in m8}
    m16_idx = {(r["dataset"], r["backbone"]): r for r in m16}

    BB_META = {
        "gru4rec":  ("GRU4Rec",  "#555555", "^"),
        "fmlprec":  ("FMLP-Rec", "#8E44AD", "s"),
        "bsarec":   ("BSARec",   "#0072B2", "P"),
        "tim4rec":  ("TiM4Rec",  "#00895E", "*"),
        "sasrec":   ("SASRec",   "#C0392B", "o"),
        "tisasrec": ("TiSASRec", "#D55E00", "D"),
    }
    # Plot Beauty (filled) and Online Retail (hollow/annotated)
    bx, by = [], []
    b_offsets = {
        "gru4rec":  (6,  1,  "left",  "center"),
        "fmlprec":  (6,  4,  "left",  "bottom"),
        "bsarec":   (6, -5,  "left",  "top"),
        "tim4rec":  (6,  3,  "left",  "bottom"),
        "sasrec":   (-4,-9,  "right", "top"),
        "tisasrec": (-6, 6,  "right", "bottom"),
    }
    for bb in ("gru4rec", "fmlprec", "bsarec", "tim4rec", "sasrec", "tisasrec"):
        gx = float(m8_idx[("beauty", bb)]["grad_last_vs_early_bm_ratio"])
        oy = float(m16_idx[("beauty", bb)]["distinct_ov_mean"])
        bx.append(gx); by.append(oy)
        nm, col, mk = BB_META[bb]
        ax1.scatter([gx], [oy], color=col, marker=mk, s=44 if mk != "*" else 66, zorder=4, edgecolor="#111111", lw=0.45)
        dx, dy, ha, va = b_offsets[bb]
        ax1.annotate(nm, (gx, oy), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, fontweight="bold", color=col, ha=ha, va=va)

    # Trend line on Beauty
    order = np.argsort(bx)
    ax1.plot(np.array(bx)[order], np.array(by)[order], color="#94A3B8", ls="--", lw=0.85, zorder=2, label="Beauty (6 families)")

    # Online Retail (hollow markers showing jump to 6.5-13.2x gradient asymmetry & 20-25% overlap)
    ox, oy_l = [], []
    for bb in ("tim4rec", "gru4rec", "bsarec", "sasrec"):
        gx = float(m8_idx[("onlineretail", bb)]["grad_last_vs_early_bm_ratio"])
        oy = float(m16_idx[("onlineretail", bb)]["distinct_ov_mean"])
        ox.append(gx); oy_l.append(oy)
        nm, col, mk = BB_META[bb]
        ax1.scatter([gx], [oy], facecolor="white", edgecolor=col, marker=mk, s=42 if mk != "*" else 62, lw=1.2, zorder=4)
    ax1.annotate("Online Retail (hollow, 4 families:\n6.5\u201313.2$\\times$, 20\u201325% ov.)",
                 xy=(12.9, 21.3), xytext=(7.8, 7.2), fontsize=6.0, color="#1E293B",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.6),
                 arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.7))
    # Callout box noting SASRec L2 attention vs residual gradient
    ax1.text(0.98, 0.96, "SASRec L2 Attn ratio:\n0.47$\\times$ (Beauty), 0.35$\\times$ (Retail)\nvs. Residual Grad:\n8.50$\\times$ / 13.23$\\times$",
             transform=ax1.transAxes, ha="right", va="top", fontsize=6.0, color="#7B241C",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FDEDED", ec="#E6B0AA", lw=0.6))

    ax1.set_xlim(0.5, 14.3)
    ax1.set_ylim(4, 73)
    ax1.set_xlabel("Input-embedding gradient asymmetry (last / early $B_m$)", fontsize=7.2)
    ax1.set_ylabel("Distinct-order Top-10 overlap (%)", fontsize=7.2)
    ax1.set_title("(a) Residual-stream gradient asymmetry vs. overlap", loc="left", fontsize=7.5, fontweight="bold", pad=4)
    ax1.grid(axis="both", color="#e0e0e0", lw=0.45, ls="--")
    ax1.tick_params(labelsize=6.9)

    # Panel (b): M7 Single-Dataset Controlled ML-1M Coarsening (1s -> 60s -> 3600s -> 86400s, fixed N=323)
    mg = [r for r in m7 if r["section"] == "ml1m_controlled_granularity" and r["regime"] == "fixed_1s_model"]
    grains = ["1", "60", "3600", "86400"]
    g_x = np.arange(len(grains))
    g_lbls = ["1 s\n(10.5%)", "60 s\n(20.4%)", "3,600 s\n(52.0%)", "86,400 s\n(54.8%)"]
    sas_ov5 = [float([r for r in mg if r["grain_seconds"] == g and r["backbone"] == "sasrec"][0]["lb5_aff_ov"]) for g in grains]
    sas_dis = [float([r for r in mg if r["grain_seconds"] == g and r["backbone"] == "sasrec"][0]["distinct_ov"]) for g in grains]
    tim_ov5 = [float([r for r in mg if r["grain_seconds"] == g and r["backbone"] == "tim4rec"][0]["lb5_aff_ov"]) for g in grains]
    tim_dis = [float([r for r in mg if r["grain_seconds"] == g and r["backbone"] == "tim4rec"][0]["distinct_ov"]) for g in grains]

    ax2.plot(g_x, sas_ov5, color="#C0392B", marker="o", ls="-", lw=1.35, ms=4.8, label="SASRec (5-perm)")
    ax2.plot(g_x, tim_ov5, color="#00895E", marker="*", ls="-", lw=1.35, ms=6.8, label="TiM4Rec (5-perm)")
    ax2.plot(g_x, sas_dis, color="#C0392B", marker="o", mfc="white", ls="--", lw=1.1, ms=4.5, label="SASRec (distinct)")
    ax2.plot(g_x, tim_dis, color="#00895E", marker="*", mfc="white", ls="--", lw=1.1, ms=6.2, label="TiM4Rec (distinct)")
    ax2.axhspan(42.5, 45.5, color="#FDEBD0", alpha=0.65, zorder=1)
    ax2.text(3.15, 47.0, "Amazon day-tie SASRec band (43\u201345%)", fontsize=6.0, color="#9C4200", ha="right", va="bottom")
    ax2.axhline(100.0, color="#0072B2", ls=":", lw=0.95)
    ax2.text(3.15, 96.8, "LBSP-Mean / LB-TiedPos (100%)", fontsize=6.0, color="#004C77", ha="right", va="top")

    ax2.set_xticks(g_x)
    ax2.set_xticklabels(g_lbls, fontsize=6.8)
    ax2.set_xlim(-0.2, 3.25)
    ax2.set_ylim(14, 106)
    ax2.set_xlabel("Timestamp coarsening grain (cohort $|B_m|\\geq 2$ rate)", fontsize=7.2)
    ax2.set_ylabel("Top-10 overlap on fixed $N=323$ cohort (%)", fontsize=7.2)
    ax2.set_title("(b) Controlled ML-1M coarsening (fixed weights)", loc="left", fontsize=7.5, fontweight="bold", pad=4)
    ax2.legend(loc="lower center", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.0, ncol=2, columnspacing=0.6, handletextpad=0.3)
    ax2.grid(axis="both", color="#e0e0e0", lw=0.45, ls="--")
    ax2.tick_params(labelsize=6.9)

    save_audited(fig, "Fig12")


if __name__ == "__main__":
    build_table1()
    build_table8()
    build_table9()
    build_appendix_costs()
    build_appendix_rev2_diagnostics()
    build_fig1_upgraded()
    build_fig5_upgraded()
    build_fig10_upgraded()
    build_fig12_m8_and_m7()
    print("[ALL DONE] All Extended Suite I tables and figures built and audited!")
