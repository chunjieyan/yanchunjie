"""Build publication-grade Fig1.pdf: Motivating Amazon Beauty Case Study Diagram
for Elsevier Neurocomputing (174mm width, Type 42 vector PDF, Okabe-Ito palette).

Visually illustrates how reversing two same-day history items in a fixed Amazon
Beauty user's final bucket B_m (17 Apr 2014 UTC) under the exact same fitted
seed-42 SASRec Control model, prefix, target, and candidate set shifts the
strictly future target from Rank #1 to Rank #335 and produces 0/10 Top-10 overlap.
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


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#4A5568", lw=0.85, ls="-",
         radius=0.014, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.002,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p


def tbox(ax, x, y, w, h, text, fc="#FFFFFF", ec="#4A5568", lw=0.85, ls="-",
         fs=6.9, fw="normal", tc="#1A1A1A", radius=0.012, ha="center",
         va="center", zorder=3):
    rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=ls, radius=radius, zorder=zorder)
    tx = x + w / 2 if ha == "center" else x + 0.010
    ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, fontweight=fw,
            color=tc, linespacing=1.18, zorder=zorder + 1)


def arrow(ax, x0, y0, x1, y1, color="#4A5568", lw=1.0, style="-|>", rad=0.0, zorder=5):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=8.5,
        color=color, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(arr)


def build_fig1():
    fig = ps.figure(94)
    ax = fig.add_axes([0.005, 0.008, 0.99, 0.984])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # TOP BAND: Observed User Timeline (Amazon Beauty)
    # =========================================================================
    rbox(ax, 0.010, 0.725, 0.980, 0.260, fc="#F7F9FC", ec="#B8C7DC", lw=0.95, radius=0.016, zorder=1)
    ax.text(
        0.025, 0.956,
        "Observed Amazon Beauty user log  (same user, fitted seed-42 SASRec Control, target & full candidate set)",
        ha="left", va="center", fontsize=7.5, fontweight="bold", color="#1A365D", zorder=3
    )

    # Timeline Node 1: Fixed Prefix
    tbox(ax, 0.024, 0.755, 0.200, 0.165,
         "Fixed Earlier Prefix $P$\n21 historical events\n(order unchanged)",
         fc="#FFFFFF", ec="#7A8FA6", lw=0.9, fs=6.6, tc="#2D3748", zorder=3)
    arrow(ax, 0.228, 0.838, 0.268, 0.838, color="#4A5568", lw=1.1)

    # Timeline Node 2: Unordered Same-Day Tied Final Bucket B_m
    rbox(ax, 0.272, 0.748, 0.424, 0.178, fc="#FFF6EC", ec="#D55E00", lw=1.2, ls="--", radius=0.014, zorder=3)
    ax.text(0.484, 0.902, "Final Tied Bucket $B_m$  (17 Apr 2014 UTC; order unobserved)",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color="#9C4200", zorder=4)
    # Two item chips inside B_m
    tbox(ax, 0.288, 0.766, 0.180, 0.098, "Item X\nEcotools bath brush",
         fc="#EBF5FB", ec="#0072B2", lw=0.9, fs=6.4, fw="bold", tc="#0B4F78", radius=0.010, zorder=4)
    ax.text(0.484, 0.815, "?", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#D55E00", zorder=4)
    tbox(ax, 0.500, 0.766, 0.180, 0.098, "Item Y\nNeutrogena hand cream",
         fc="#FEF0E6", ec="#CC5500", lw=0.9, fs=6.4, fw="bold", tc="#8C3600", radius=0.010, zorder=4)

    arrow(ax, 0.700, 0.838, 0.738, 0.838, color="#00895E", lw=1.1)

    # Timeline Node 3: Strictly Future Target y
    tbox(ax, 0.742, 0.755, 0.234, 0.165,
         "Strictly Future Target $y$\nNeutrogena Acne Wash Scrub\n25 Jun 2014  ($b(y) > b(B_m)$)",
         fc="#E9F7EF", ec="#00895E", lw=1.1, fs=6.5, fw="bold", tc="#0B5345", zorder=3)

    # =========================================================================
    # BRANCHING ARROWS FROM B_m -> (a) Legal Order A & (b) Legal Order B
    # =========================================================================
    arrow(ax, 0.415, 0.744, 0.255, 0.665, color="#0072B2", lw=1.2, rad=0.10)
    arrow(ax, 0.560, 0.744, 0.745, 0.665, color="#C0392B", lw=1.2, rad=-0.10)
    tbox(ax, 0.432, 0.674, 0.136, 0.044, "Swap $X \\leftrightarrow Y$",
         fc="#FFFFFF", ec="#D55E00", lw=0.85, fs=6.5, fw="bold", tc="#9C4200", radius=0.010, zorder=6)

    # =========================================================================
    # LEFT PANEL (a): Legal Order A  (X -> Y)
    # =========================================================================
    rbox(ax, 0.010, 0.115, 0.478, 0.548, fc="#F5FAFE", ec="#0072B2", lw=1.0, radius=0.016, zorder=1)
    ax.text(0.025, 0.638, "(a) Legal Order A:  Ecotools bath brush $\\rightarrow$ Neutrogena hand cream",
            ha="left", va="center", fontsize=6.5, fontweight="bold", color="#0B4F78", zorder=3)

    # Linearized input tokens (a)
    tbox(ax, 0.024, 0.545, 0.112, 0.068, "Prefix $P$\n(pos 1–21)",
         fc="#FFFFFF", ec="#7A8FA6", lw=0.75, fs=6.2, tc="#334155", radius=0.009, zorder=3)
    arrow(ax, 0.138, 0.579, 0.156, 0.579, color="#64748B", lw=0.85)
    tbox(ax, 0.158, 0.545, 0.144, 0.068, "pos 22: Item X\nBath brush",
         fc="#EBF5FB", ec="#0072B2", lw=0.9, fs=6.2, fw="bold", tc="#0B4F78", radius=0.009, zorder=3)
    arrow(ax, 0.304, 0.579, 0.322, 0.579, color="#64748B", lw=0.85)
    tbox(ax, 0.324, 0.545, 0.150, 0.068, "pos 23: Item Y\nHand cream",
         fc="#FEF0E6", ec="#CC5500", lw=0.9, fs=6.2, fw="bold", tc="#8C3600", radius=0.009, zorder=3)

    # Arrow -> Shared Model (a)
    arrow(ax, 0.249, 0.542, 0.249, 0.506, color="#0072B2", lw=1.0)
    tbox(ax, 0.085, 0.448, 0.328, 0.054,
         "Fitted SASRec Control  (seed 42, fixed weights $\\theta$)",
         fc="#2C3E50", ec="#1A252F", lw=0.8, fs=6.6, fw="bold", tc="#FFFFFF", radius=0.010, zorder=3)
    arrow(ax, 0.249, 0.445, 0.249, 0.409, color="#0072B2", lw=1.0)

    # Ranked output card (a)
    rbox(ax, 0.024, 0.132, 0.450, 0.272, fc="#FFFFFF", ec="#CBD5E1", lw=0.8, radius=0.012, zorder=2)
    ax.text(0.036, 0.383, "Top-3 Recommendations (full catalogue)",
            ha="left", va="center", fontsize=6.4, fontweight="bold", color="#475569", zorder=3)

    # Row #1 (TARGET HIT)
    rbox(ax, 0.034, 0.304, 0.430, 0.056, fc="#E9F7EF", ec="#00895E", lw=0.95, radius=0.008, zorder=3)
    tbox(ax, 0.040, 0.312, 0.044, 0.040, "#1", fc="#00895E", ec="#00895E", lw=0.5, fs=6.4, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.094, 0.332, "Neutrogena Acne Wash Scrub", ha="left", va="center", fontsize=6.7, fontweight="bold", color="#0B5345", zorder=4)
    tbox(ax, 0.362, 0.312, 0.096, 0.040, "TARGET HIT", fc="#00895E", ec="#00895E", lw=0.5, fs=5.8, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)

    # Row #2
    rbox(ax, 0.034, 0.244, 0.430, 0.050, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, radius=0.007, zorder=3)
    tbox(ax, 0.040, 0.250, 0.044, 0.038, "#2", fc="#64748B", ec="#64748B", lw=0.4, fs=6.2, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.094, 0.269, "Neutrogena Oil-Free Moisture", ha="left", va="center", fontsize=6.5, color="#334155", zorder=4)

    # Row #3
    rbox(ax, 0.034, 0.188, 0.430, 0.050, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, radius=0.007, zorder=3)
    tbox(ax, 0.040, 0.194, 0.044, 0.038, "#3", fc="#64748B", ec="#64748B", lw=0.4, fs=6.2, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.094, 0.213, "Sunburnt After Sun Relief", ha="left", va="center", fontsize=6.5, color="#334155", zorder=4)

    # Outcome footer inside (a)
    ax.text(0.249, 0.156, "Outcome: Target ranked #1  (Hit@10 = 1)",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color="#0B5345", zorder=4)

    # =========================================================================
    # RIGHT PANEL (b): Legal Order B  (Y -> X)
    # =========================================================================
    rbox(ax, 0.512, 0.115, 0.478, 0.548, fc="#FDF6F5", ec="#C0392B", lw=1.0, radius=0.016, zorder=1)
    ax.text(0.527, 0.638, "(b) Legal Order B:  Neutrogena hand cream $\\rightarrow$ Ecotools bath brush",
            ha="left", va="center", fontsize=6.5, fontweight="bold", color="#922B21", zorder=3)

    # Linearized input tokens (b) -- swapped X and Y!
    tbox(ax, 0.526, 0.545, 0.112, 0.068, "Prefix $P$\n(pos 1–21)",
         fc="#FFFFFF", ec="#7A8FA6", lw=0.75, fs=6.2, tc="#334155", radius=0.009, zorder=3)
    arrow(ax, 0.640, 0.579, 0.658, 0.579, color="#64748B", lw=0.85)
    tbox(ax, 0.660, 0.545, 0.150, 0.068, "pos 22: Item Y\nHand cream",
         fc="#FEF0E6", ec="#CC5500", lw=0.9, fs=6.2, fw="bold", tc="#8C3600", radius=0.009, zorder=3)
    arrow(ax, 0.812, 0.579, 0.830, 0.579, color="#64748B", lw=0.85)
    tbox(ax, 0.832, 0.545, 0.144, 0.068, "pos 23: Item X\nBath brush",
         fc="#EBF5FB", ec="#0072B2", lw=0.9, fs=6.2, fw="bold", tc="#0B4F78", radius=0.009, zorder=3)

    # Arrow -> Shared Model (b)
    arrow(ax, 0.751, 0.542, 0.751, 0.506, color="#C0392B", lw=1.0)
    tbox(ax, 0.587, 0.448, 0.328, 0.054,
         "Fitted SASRec Control  (seed 42, fixed weights $\\theta$)",
         fc="#2C3E50", ec="#1A252F", lw=0.8, fs=6.6, fw="bold", tc="#FFFFFF", radius=0.010, zorder=3)
    arrow(ax, 0.751, 0.445, 0.751, 0.409, color="#C0392B", lw=1.0)

    # Ranked output card (b)
    rbox(ax, 0.526, 0.132, 0.450, 0.272, fc="#FFFFFF", ec="#CBD5E1", lw=0.8, radius=0.012, zorder=2)
    ax.text(0.538, 0.383, "Top-3 Recommendations (completely replaced)",
            ha="left", va="center", fontsize=6.4, fontweight="bold", color="#922B21", zorder=3)

    # Row #1
    rbox(ax, 0.536, 0.308, 0.430, 0.050, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, radius=0.007, zorder=3)
    tbox(ax, 0.542, 0.314, 0.044, 0.038, "#1", fc="#64748B", ec="#64748B", lw=0.4, fs=6.2, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.596, 0.333, "Gold Bond Healing Lotion", ha="left", va="center", fontsize=6.5, color="#334155", zorder=4)

    # Row #2
    rbox(ax, 0.536, 0.252, 0.430, 0.050, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, radius=0.007, zorder=3)
    tbox(ax, 0.542, 0.258, 0.044, 0.038, "#2", fc="#64748B", ec="#64748B", lw=0.4, fs=6.2, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.596, 0.277, "Aquasentials bath sponge", ha="left", va="center", fontsize=6.5, color="#334155", zorder=4)

    # Row #3
    rbox(ax, 0.536, 0.196, 0.430, 0.050, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, radius=0.007, zorder=3)
    tbox(ax, 0.542, 0.202, 0.044, 0.038, "#3", fc="#64748B", ec="#64748B", lw=0.4, fs=6.2, fw="bold", tc="#FFFFFF", radius=0.006, zorder=4)
    ax.text(0.596, 0.221, "Neutrogena cleansing towelettes", ha="left", va="center", fontsize=6.5, color="#334155", zorder=4)

    # Dropped target alert row inside (b)
    rbox(ax, 0.536, 0.140, 0.430, 0.046, fc="#FDEDED", ec="#C0392B", lw=0.9, ls="--", radius=0.007, zorder=3)
    tbox(ax, 0.542, 0.146, 0.062, 0.034, "#335", fc="#C0392B", ec="#C0392B", lw=0.4, fs=6.1, fw="bold", tc="#FFFFFF", radius=0.005, zorder=4)
    ax.text(0.614, 0.163, "Target drops $-334$ ranks  (Hit@10 = 0)", ha="left", va="center", fontsize=6.5, fontweight="bold", color="#922B21", zorder=4)

    # =========================================================================
    # BOTTOM SUMMARY STRIP
    # =========================================================================
    tbox(ax, 0.010, 0.015, 0.980, 0.072,
         "Arbitrary tie-breaking (identical log & fixed model):   "
         "Top-10 Overlap = 0 / 10 (0%)    |    Target Rank: #1 $\\rightarrow$ #335  (Hit Flip)",
         fc="#EEF2F7", ec="#64748B", lw=0.9, fs=6.7, fw="bold", tc="#1E293B", radius=0.012, zorder=3)

    out_pdf = OUT / "Fig1.pdf"
    fig.savefig(out_pdf, format="pdf")
    # Also save crisp PNG in scratch for immediate visual inspection
    png_preview = Path(r"C:\Users\22112\.t3\userdata\providers\antigravity\ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32\antigravity-acp\brain\b2bf50e6-747e-489b-aeb6-783969ea74ea\scratch\preview_fig1_new.png")
    fig.savefig(png_preview, dpi=220)
    plt.close(fig)
    print(f"[OK] Saved redesigned {out_pdf} and {png_preview}")


if __name__ == "__main__":
    build_fig1()
