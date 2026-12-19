"""Build publication-grade Fig2.pdf: Neural Architecture & Set-Pooling Overview
for Elsevier Neurocomputing (174mm width, Type 42 vector PDF, Okabe-Ito palette).

Clearly illustrates:
  1. Timestamp-tied log -> temporal buckets H = (B_1, ..., B_m), strict target b(y) > b(B_m)
     (excluding tied target x), and local (Omega_last) vs. global (Omega_all) legal permutations.
  2. All five compared intervention regimes: Control, Shuffle, Ensemble, LBSP (Local), ABSP (Global).
  3. Downstream architecture-agnostic attachment to 10 backbones across 9 neural paradigms
     -> uncompressed history masking -> deterministic Top-10 ranking.
"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_style as ps

OUT = HERE.parent / "figures"


def box(ax, x, y, w, h, text, fc="#F8F9FA", ec="#444444", lw=0.8, fs=7.3,
        fw="normal", tc="#1A1A1A", radius=0.015, ha="center", va="center", zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(patch)
    tx = x + w / 2 if ha == "center" else x + 0.012
    ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, fontweight=fw,
            color=tc, linespacing=1.22, zorder=zorder + 1)
    return patch


def arrow(ax, x0, y0, x1, y1, color="#555555", lw=0.9, style="-|>", rad=0.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=8.5,
        color=color, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}", zorder=4
    )
    ax.add_patch(arr)


def build_fig2():
    fig = ps.figure(108)
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # TOP BAND: Temporal Bucket Formulation & Strict Target Eligibility
    # =========================================================================
    bg_top = FancyBboxPatch(
        (0.01, 0.72), 0.98, 0.265,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor="#F7F9FC", edgecolor="#B8C7DC", linewidth=0.9, zorder=1
    )
    ax.add_patch(bg_top)
    ax.text(
        0.024, 0.958,
        "(a) Observed timestamp buckets, strict cross-bucket target eligibility, and legal permutation spaces",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color="#1A365D", zorder=2
    )

    # Buckets B1 ... B_{m-1}, B_m, excluded x, strict target y
    box(ax, 0.025, 0.805, 0.145, 0.115,
        "Earlier bucket $B_1$\n$\\{i_1, i_2\\}$ at $b_1$",
        fc="#FFFFFF", ec="#7A8FA6", fs=7.0)
    ax.text(0.188, 0.862, "...", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#555555")
    box(ax, 0.210, 0.805, 0.165, 0.115,
        "Prefix bucket $B_{m-1}$\n$\\{i_k, i_{k+1}\\}$ at $b_{m-1}$",
        fc="#FFFFFF", ec="#7A8FA6", fs=7.0)
    arrow(ax, 0.379, 0.862, 0.415, 0.862, color="#4A5568")

    box(ax, 0.418, 0.805, 0.190, 0.115,
        "Final bucket $B_m$ ($|B_m|\\geq 2$)\n$\\{a, b, c\\}$ at $b(B_m)$",
        fc="#FFF5EB", ec="#D55E00", lw=1.1, fs=7.1, fw="bold", tc="#8C3B00")
    arrow(ax, 0.612, 0.862, 0.652, 0.862, color="#4A5568")

    box(ax, 0.655, 0.805, 0.140, 0.115,
        "Tied record $x$\n$b(x)=b(B_m)$\n(EXCLUDED)",
        fc="#FDEDED", ec="#C0392B", lw=0.9, fs=6.7, fw="bold", tc="#922B21")
    arrow(ax, 0.799, 0.862, 0.835, 0.862, color="#00895E")

    box(ax, 0.838, 0.805, 0.140, 0.115,
        "Strict target $y$\n$b(y) > b(B_m)$\n(FIXED)",
        fc="#E9F7EF", ec="#00895E", lw=1.1, fs=7.0, fw="bold", tc="#0B5345")

    # Permutation scope callouts
    ax.text(
        0.50, 0.752,
        r"Local legal space $\Omega_{\mathrm{last}}(H)$: fix prefix $P$, permute only $B_m$ (17.2–34.9% users)   |   "
        r"Global legal space $\Omega_{\mathrm{all}}(H)$: permute every tied $B_k$ (81.7–97.8% users)",
        ha="center", va="center", fontsize=6.8, color="#333333", zorder=3
    )

    # =========================================================================
    # BOTTOM BAND: 5 Intervention Regimes -> 10 Backbones -> Masking & Ranking
    # =========================================================================
    ax.text(
        0.015, 0.680,
        "(b) Intervention stages across compared remedies and architecture-agnostic front-end set pooling (LBSP & ABSP)",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color="#1A365D", zorder=2
    )

    # Column headers
    headers = [
        (0.015, 0.130, "Method"),
        (0.155, 0.255, "Training-time Input"),
        (0.420, 0.270, "Inference-time Input / Symmetry"),
        (0.705, 0.285, "Unified Backbone & Strict Ranking"),
    ]
    for hx, hw, htxt in headers:
        box(ax, hx, 0.610, hw, 0.048, htxt, fc="#2C3E50", ec="#2C3E50", lw=0.5, fs=7.1, fw="bold", tc="white", radius=0.008)

    rows = [
        ("Control", "#F4F5F7", "#555555", "#222222",
         "Canonical linearized sequence\n(arbitrary within-bucket slots)",
         "One arbitrary legal order $\\pi(B_m)$\n(No invariance; 20–57% Top-10 jitter)"),
        ("Shuffle", "#EBF5FB", "#0072B2", "#004C77",
         "Randomly shuffle all tied buckets\neach epoch (data augmentation)",
         "One arbitrary legal order $\\pi(B_m)$\n(Approximate only; +8–11 pp overlap)"),
        ("Ensemble", "#FEF5E7", "#D55E00", "#8C3B00",
         "Reuse fitted Control checkpoint\n(zero extra training)",
         "Average 5 raw-score views pre-mask\n(Incomplete; 5.2–6.5× inference cost)"),
        ("LBSP\n(Local)", "#E8F8F5", "#00895E", "#0B5345",
         "Canonical sort + pool $B_m \\to z_m=\\phi(B_m)$\nbefore positional/time encoding",
         "Exact $\\phi(B_m)$ before positions\n100.0% $\\Omega_{\\mathrm{last}}$ inv. (0 params, <6% cost)"),
        ("ABSP\n(Global)", "#E6F4EA", "#006D4A", "#084B36",
         "Canonical sort + pool EVERY $B_k \\to z_k$\nbefore positional encoding (compresses $L$)",
         "Exact $\\phi_{\\mathrm{mean}}(B_k)$ on all $B_1\\ldots B_m$\n100.0% $\\Omega_{\\mathrm{last}}$ & $\\Omega_{\\mathrm{all}}$ inv. (0 params)"),
    ]

    y_positions = [0.500, 0.390, 0.280, 0.165, 0.050]
    row_h = 0.095
    for (name, fc, ec, tc, tr_txt, inf_txt), ry in zip(rows, y_positions):
        lw = 1.2 if "SP" in name else 0.75
        box(ax, 0.015, ry, 0.130, row_h, name, fc=fc, ec=ec, lw=lw, fs=7.2, fw="bold", tc=tc, radius=0.010)
        box(ax, 0.155, ry, 0.255, row_h, tr_txt, fc="#FFFFFF", ec=ec, lw=0.65, fs=6.7, tc="#222222", radius=0.010)
        box(ax, 0.420, ry, 0.270, row_h, inf_txt, fc=fc if "SP" in name else "#FFFFFF", ec=ec, lw=lw, fs=6.65,
            fw="bold" if "SP" in name else "normal", tc=tc if "SP" in name else "#222222", radius=0.010)
        arrow(ax, 0.692, ry + row_h / 2, 0.713, ry + row_h / 2, color=ec, lw=0.95)

    # Right column: Downstream 10-backbone encoder + strict evaluation stack
    box(
        ax, 0.715, 0.310, 0.275, 0.285,
        "Unchanged Sequence Backbone\n(10 Models, 9 Neural Paradigms)\n"
        "─────────────────────\n"
        "• Self-Attn: SASRec, LSAB, TiCoSeRec\n"
        "• Time-Attn: TiSASRec\n"
        "• Spectral: FMLP-Rec, BSARec\n"
        "• RNN: GRU4Rec\n"
        "• State Space: LRURec, TiM4Rec (SSD)\n"
        "• Latent Reasoning: ReaRec (PRL)",
        fc="#F4F6FA", ec="#34495E", lw=1.0, fs=6.55, tc="#1A1A1A", radius=0.012
    )
    arrow(ax, 0.852, 0.308, 0.852, 0.252, color="#34495E", lw=1.0)

    box(
        ax, 0.715, 0.155, 0.275, 0.095,
        "Uncompressed History Mask\nMask all seen items in raw $H \\setminus \\{y\\}$\n(identical candidates across views)",
        fc="#FFFDF5", ec="#B7950B", lw=0.85, fs=6.6, tc="#5D4B00", radius=0.010
    )
    arrow(ax, 0.852, 0.153, 0.852, 0.118, color="#34495E", lw=1.0)

    box(
        ax, 0.715, 0.050, 0.275, 0.066,
        "Deterministic Full-Catalogue Ranking\nTop-10 Overlap, Hit-Flip, NDCG@10",
        fc="#EBF5FB", ec="#0072B2", lw=0.95, fs=6.7, fw="bold", tc="#004C77", radius=0.010
    )

    # Bottom caption bar
    ax.text(
        0.50, 0.016,
        r"Poolers ablated on SASRec: Mean (0 params), Max (0 params), Attn (+4,224), and cardinality-aware DeepSets (+16,896).",
        ha="center", va="center", fontsize=6.7, style="italic", color="#444444"
    )

    fig.canvas.draw()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "Fig2.png", dpi=220, bbox_inches=None, pad_inches=0)
    ps.save(fig, OUT / "Fig2.pdf")
    print("[OK] Built new vector neural framework Fig2.pdf & Fig2.png")


if __name__ == "__main__":
    build_fig2()
