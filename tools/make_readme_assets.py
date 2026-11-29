"""Build the README assets: hero banner and result cards.

Usage: python tools/make_readme_assets.py [repo-root]

Every number is read from code/results/*.json, except the hero spectra, which are
computed here from the operators in code/ (two 80 x 80 eigenvalue problems).
Nothing is typed in by hand. Fonts are vendored in tools/fonts (SIL OFL).
Curated paper figures (assets/paper_*.png) are copied from figures/*.png when
the drivers in code/ have been run; missing figures are skipped.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
RES, FIG = SRC / "code" / "results", SRC / "figures"
OUT = HERE.parent / "assets"
OUT.mkdir(exist_ok=True)

for f in sorted((HERE / "fonts").glob("*.ttf")):
    fm.fontManager.addfont(str(f))
SERIF, SANS = "IBM Plex Serif", "Instrument Sans"

# Lab palette. Ours: ember (BMF) and deep blue (BMG). Every competitor is grey,
# so the eye finds the two spline routes first.
NAVY, CHALK, EMBER, BLUE = "#090D1E", "#EEF0F4", "#D6604D", "#24467A"
INK, SUB, GRID = "#1A2033", "#5F6880", "#E7E9EE"
G1, G2, G3, G4 = "#7E879A", "#A3AAB8", "#C4C9D3", "#DADDE4"

plt.rcParams.update({
    "font.family": SANS, "font.size": 10, "text.color": INK,
    "axes.edgecolor": "#9AA1B0", "axes.labelcolor": INK, "axes.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "xtick.color": SUB, "ytick.color": SUB, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9,
    "mathtext.fontset": "custom", "mathtext.rm": SERIF, "mathtext.it": f"{SERIF}:italic",
    "mathtext.bf": f"{SERIF}:bold",
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200,
})
LAM = r"$\lambda$"


def header(fig, headline, sub, top=0.955):
    """Left-aligned takeaway headline plus a grey line saying what was measured."""
    fig.text(0.012, top, headline, fontsize=13.5, family=SERIF, fontweight="bold", color=INK, va="top")
    fig.text(0.012, top - 0.085, sub, fontsize=9.2, color=SUB, va="top")


def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", name)


# ============================================================== hero banner
sys.path.insert(0, str(SRC / "code"))
import boundary_spline_analysis as ba  # noqa: E402


def acoustic_spectrum(kind, q=6, npts=41):
    """Eigenvalues of the closed-box acoustic operator on [p; u_interior]
    (same construction as code/s6_wall_longtime_cliff.py)."""
    d = ba.build_operator(kind, q, npts).matrix
    A = np.block([[np.zeros((npts, npts)), -d[:, 1:-1]], [-d[1:-1, :], np.zeros((npts - 2, npts - 2))]])
    return np.linalg.eigvals(A)


ev_E, ev_B = acoustic_spectrum("E"), acoustic_spectrum("I")   # explicit closure, BMG

W, H = 8.0, 2.8
fig = plt.figure(figsize=(W, H))
fig.patch.set_facecolor(NAVY)
t = fig.add_axes([0, 0, 1, 1]); t.axis("off"); t.set_xlim(0, W); t.set_ylim(0, H)
t.text(0.42, 2.18, "Energy-stable", color=CHALK, fontsize=21, family=SERIF, fontweight="bold")
t.text(0.42, 1.80, "SBP wall closures", color=CHALK, fontsize=21, family=SERIF, fontweight="bold")
t.text(0.42, 1.42, "High-order B-spline summation-by-parts operators\nfor bounded CFD and thermal-fluid problems",
       color="#B9C0CF", fontsize=8.6, va="top", linespacing=1.45)
t.text(0.42, 0.30, "Yong Yi Bay  and  Kathleen A. Yearick", color="#7D879C", fontsize=7.6)

ax = fig.add_axes([0.445, 0.12, 0.525, 0.78]); ax.set_facecolor(NAVY); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks([]); ax.set_yticks([])
IM, GAP, RES_SCALE = 265, 1.25, 0.019          # Re(lambda) drawn enlarged; stated in the footnote
ax.set_xlim(-IM, IM); ax.set_ylim(-0.66, GAP + 0.52)


def strip(y, ev, tick, label, sub, sub_col, growth=False):
    re, im = ev.real, ev.imag
    ax.axhspan(y + 0.005, y + 0.30, color=EMBER, alpha=0.06, lw=0, zorder=0)
    ax.axhline(y, color="#2A3350", lw=0.9, zorder=1)
    on = np.abs(re) < 1e-6
    ax.vlines(im[on], y - 0.075, y + 0.075, color=tick, lw=0.75, zorder=3)
    if (~on).any():
        top = y + re[~on] * RES_SCALE
        ax.vlines(im[~on], y, top, color=EMBER, lw=0.8, zorder=2)
        ax.scatter(im[~on], top, s=18, color=EMBER, zorder=4, edgecolor=NAVY, lw=0.6)
    ax.text(-IM, y + 0.36, label, color=CHALK, fontsize=7.6, fontweight="bold", va="bottom")
    ax.text(-IM, y - 0.31, sub, color=sub_col, fontsize=6.6, va="top")
    if growth:
        ax.text(IM, y + 0.27, f"Re {LAM} > 0: growth", color="#A0584C", fontsize=5.8, ha="right", va="top")


emax, n_off = ev_E.real.max(), int((ev_E.real > 1e-6).sum() + (ev_E.real < -1e-6).sum())
strip(GAP, ev_E, "#7D879C", "Standard explicit sixth-order closure",
      f"{n_off} eigenvalues leave the axis (max Re {LAM} = +{emax:.1f}): energy grows like $e^{{{emax:.0f}t}}$",
      "#E89384", growth=True)
strip(0.0, ev_B, CHALK, "B-spline SBP closure (BMG), same order and grid",
      f"all {ev_B.size} eigenvalues on the imaginary axis (max |Re {LAM}| = {np.abs(ev_B.real).max():.0e}, "
      "round-off): energy is conserved", "#B9C0CF")
ax.text(IM, -0.60, f"Eigenvalues {LAM} of closed-box acoustics, q = 6, N = 41.  Im {LAM} runs left to right; "
        f"Re {LAM} not to scale.", color="#7D879C", fontsize=5.4, ha="right", va="center")
fig.savefig(OUT / "hero.png", dpi=200, facecolor=NAVY); plt.close(fig); print("wrote hero.png")

# ============================================================== card: long-time stability
lt = json.load(open(RES / "wall_longtime_cliff_summary.json"))
err = {k: v["final"] for k, v in lt["longtime_error"].items()}
names = [("BMF", "BMF (ours)", EMBER), ("BMG", "BMG (ours)", BLUE),
         ("CSB-T6", "published compact closure (CSB T6)", G1), ("SBP6-BO", "boundary-optimized SBP6 (2018)", G1),
         ("SBP", "classical diagonal-norm SBP", G1), ("CSB-E6", "published explicit closure (CSB E6)", G1),
         ("C6-CB3", "compact, published wall row", G3), ("C", "compact (Padé)", G3),
         ("DRP", "dispersion-tuned (DRP)", G3), ("E", "explicit one-sided", G3), ("C6F", "compact + 10th-order filter", G3)]
names.sort(key=lambda r: err[r[0]])
CAP = 1e2
fig, ax = plt.subplots(figsize=(8, 4.5))
fig.subplots_adjust(left=0.30, right=0.965, top=0.80, bottom=0.12)
ys = np.arange(len(names))[::-1]
for y, (k, lab, col) in zip(ys, names):
    v = err[k]
    ours = k.startswith("BM")
    if v < 1:
        ax.barh(y, v, height=0.62, color=col, left=1e-10, zorder=3)
        ax.text(v * 1.6, y, f"{v:.1e}", va="center", fontsize=8.6, color=INK if ours else SUB,
                fontweight="bold" if ours else "normal")
    else:
        ax.barh(y, CAP, height=0.62, color="white", edgecolor=G3, hatch="////", lw=0.6, left=1e-10, zorder=3)
        ax.text(CAP * 0.5, y, f"diverged ({v:.0e})", va="center", ha="right", fontsize=8.2, color=SUB,
                bbox=dict(fc="white", ec="none", pad=1.2), zorder=4)
ax.set_yticks(ys); ax.set_yticklabels([n[1] for n in names])
for lbl, (k, _, col) in zip(ax.get_yticklabels(), names):
    if k.startswith("BM"): lbl.set_color(col); lbl.set_fontweight("bold")
ax.set_xscale("log"); ax.set_xlim(1e-10, CAP); ax.grid(axis="y", visible=False)
ax.axvline(1, color=G2, lw=0.8, ls=(0, (2, 2)), zorder=2)
ax.text(1.15, ys[0] + 0.62, "error = 1", fontsize=7.8, color=SUB, va="bottom")
ax.set_xlabel(r"relative $L^2$ error after six wall transits ($t$ = 6)")
ratio = err["CSB-T6"] / err["BMF"]
mant, expo = f"{ratio:.1e}".split("e")
header(fig, rf"Long-time stability: ${mant}\times10^{{{int(expo)}}}$ times lower error than the best published closure",
       f"Closed-box acoustics, sixth order, N = {lt['N']}. Unstable closures blow up within one transit; "
       "stable classical SBP stalls at 1e-2.")
save(fig, "card_longtime_stability.png")

# ============================================================== card: convergence orders
hc = json.load(open(RES / "heat_cavity_convergence_summary.json"))["measured_slopes"]
fams = [("E", "explicit", G4), ("C", "compact", G3), ("SBP", "classical SBP", G1), ("BMF", "BMF (ours)", EMBER), ("BMG", "BMG (ours)", BLUE)]
fig, ax = plt.subplots(figsize=(8, 4.2))
fig.subplots_adjust(left=0.08, right=0.985, top=0.78, bottom=0.12)
w = 0.155
for i, (k, lab, col) in enumerate(fams):
    vals = [hc[f"{k}{q}"] for q in (4, 6, 8)]
    xs = np.arange(3) + (i - 2) * w
    ax.bar(xs, vals, w * 0.9, color=col, label=lab, zorder=3)
    if k.startswith("BM"):
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.18, f"{v:.1f}", ha="center", fontsize=8.6, color=col, fontweight="bold")
    if k == "SBP":
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.18, f"{v:.1f}", ha="center", fontsize=8, color=SUB)
for j, q in enumerate((4, 6, 8)):
    ax.hlines(q, j - 0.42, j + 0.42, colors=INK, linestyles=(0, (4, 2)), lw=1.0, zorder=4)
    ax.text(j + 0.43, q, f"formal\norder {q}", fontsize=7.4, color=SUB, va="center", linespacing=1.1)
ax.set_xticks(range(3)); ax.set_xticklabels(["4th-order schemes", "6th-order schemes", "8th-order schemes"])
ax.tick_params(axis="x", length=0, labelsize=9.6, labelcolor=INK)
ax.set_ylabel("measured convergence order"); ax.set_ylim(0, 11); ax.set_xlim(-0.55, 2.75); ax.grid(axis="x", visible=False)
ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.04), handlelength=1.2, columnspacing=1.4)
lost = [q - hc[f"SBP{q}"] for q in (4, 6, 8)]
header(fig, f"Formal order kept at the wall, where classical SBP loses {min(lost):.1f} to {max(lost):.1f} orders",
       r"Wall-bounded heat cavity, slope of the relative $L^2$ error over N = 33 to 129. "
       "The DRP family diverges and is omitted.")
save(fig, "card_convergence_orders.png")

# ============================================================== card: cost vs accuracy
wc = json.load(open(RES / "wallclock_cost.json"))["cases"]
style = {"E6": ("explicit", G3, "o"), "C6": ("compact", G3, "s"), "SBP6": ("classical SBP", G1, "D"),
         "DRP6": ("DRP", G2, "^"), "BMF6": ("BMF (ours)", EMBER, "o"), "BMG6": ("BMG (ours)", BLUE, "s")}
fig, ax = plt.subplots(figsize=(8, 4.4))
fig.subplots_adjust(left=0.10, right=0.985, top=0.80, bottom=0.13)
best_nodal = min(c["rel_l2"] for c in wc if not c["label"].startswith("BM"))
best_spline = min(c["rel_l2"] for c in wc if c["label"].startswith("BM"))
for lab, (name, col, mk) in style.items():
    cs = sorted([c for c in wc if c["label"] == lab], key=lambda c: c["npts"])
    ours = lab.startswith("BM")
    ax.loglog([c["median_cpu_seconds"] for c in cs], [c["rel_l2"] for c in cs], marker=mk, color=col,
              lw=2.4 if ours else 1.2, ms=5.5 if ours else 4, label=name, zorder=3 if ours else 2,
              markeredgecolor="white", markeredgewidth=0.6)
ax.axhspan(best_spline * 0.3, best_nodal, color=EMBER, alpha=0.06, lw=0, zorder=0)
ax.axhline(best_nodal, color=G1, ls=(0, (2, 2)), lw=0.9)
ax.text(ax.get_xlim()[0] * 1.15, best_nodal * 1.25, f"best any nodal closure reaches: {best_nodal:.1e}", color=SUB, fontsize=8.2)
ax.text(ax.get_xlim()[1] / 1.15, best_spline * 0.45, "reached only by the spline closures",
        color=EMBER, fontsize=8.2, ha="right", va="top")
ax.set_xlabel("single-thread CPU time per complete march [s] (median of 5)")
ax.set_ylabel(r"relative $L^2$ error at $t$ = 2")
ax.legend(ncol=3, loc="upper right")
header(fig, f"Accuracy per CPU second: splines reach {best_spline:.1e}, nodal closures stop at {best_nodal:.1e}",
       "Sixth-order heat cavity, assembly included, each family at its own stable time step.")
save(fig, "card_cost_accuracy.png")

# ============================================================== card: inf-sup
cert = json.load(open(RES / "bmf_hdiv_projection_certificate.json"))
sweep = json.load(open(RES / "infsup_sweep.json"))
fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.9), gridspec_kw=dict(width_ratios=[1, 1.15]))
fig.subplots_adjust(left=0.085, right=0.985, top=0.74, bottom=0.15, wspace=0.28)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("ember_blue", [EMBER, BLUE])
for p in range(2, 9):
    rows = [c for c in cert["grid_cells"] if c["degree"] == p]
    el = [c["npts"] - p for c in rows]
    e = [max(c["beta_relative_error_to_pi"], 1e-16) for c in rows]
    a.semilogy(el, e, "o-", color=cmap((p - 2) / 6), lw=1.6, ms=4, label=f"p = {p}", markeredgecolor="white", markeredgewidth=0.5)
a.axhspan(1e-16, 1e-11, color=GRID, zorder=0)
a.text(4.2, 2e-14, "round-off floor", color=SUB, fontsize=8)
a.set_xticks([4, 8, 16]); a.set_xlabel("elements per direction")
a.set_ylabel(r"$|\beta_h/\pi - 1|$"); a.set_ylim(1e-14, 1e-2)
a.set_title("Divergence-conforming BMF pair", fontsize=10, color=INK, loc="left")
a.legend(ncol=2, fontsize=7.6, loc="upper right", handlelength=1.4)
for br, tgt, mk, col, lab in [("equal_order", np.pi, "o", EMBER, r"equal order, limit $\pi$"),
                              ("reduced_order", np.pi * np.sqrt(2), "s", BLUE, r"reduced order, limit $\pi\sqrt{2}$")]:
    r = sweep["sweep"][br]
    N = np.array([c["Nv"] for c in r]); e = np.array([abs(c["beta"] / tgt - 1) for c in r])
    lob = np.array([c["method"].startswith("lobpcg") for c in r])
    b.scatter(N[~lob], np.maximum(e[~lob], 1e-16), marker=mk, s=16, color=col, alpha=.8, label=lab, lw=0)
    if lob.any():
        b.scatter(N[lob], np.maximum(e[lob], 1e-16), marker=mk, s=24, facecolor="white", edgecolor=col, lw=1.2)
b.scatter([], [], marker="s", s=24, facecolor="white", edgecolor=BLUE, lw=1.2, label="matrix-free LOBPCG cells")
b.set_xscale("log", base=2); b.set_yscale("log"); b.set_ylim(1e-14, 1e0); b.set_ylabel(r"$|\beta_h/\beta_\infty - 1|$")
b.set_xticks([9, 33, 129, 513]); b.set_xticklabels(["9", "33", "129", "513"])
b.set_xlabel("velocity basis functions per direction")
b.set_title("Galerkin pairing, p = 2 to 8", fontsize=10, color=INK, loc="left")
b.legend(fontsize=7.6, loc="upper right")
header(fig, "No spurious pressure modes at any degree: the inf-sup constant converges",
       "Discrete inf-sup constant of the velocity-pressure pair, p = 2 to 8, up to 513 basis functions per direction.",
       top=0.965)
save(fig, "card_infsup.png")

# ============================================================== curated paper figures (downsized copies)
for name, out in [("fig_s6_analytic_wake_bmg_flow.png", "paper_wake_flow.png"), ("fig_s5_checkerboard_fix.png", "paper_checkerboard.png"),
                  ("fig_s5_green_to_sbp.png", "paper_green_to_sbp.png")]:
    if not (FIG / name).exists():
        print(f"skip {name} (figures/ not generated)"); continue
    im = Image.open(FIG / name).convert("RGB")
    if im.width > 1600: im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
    im.save(OUT / out, optimize=True)
print("done")
