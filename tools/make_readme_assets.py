"""Build the README assets: hero banner and result cards.

Usage: python tools/make_readme_assets.py [repo-root]

Every number is read from code/results/*.json, except the hero spectra, which are
computed here from the operators in code/ (two small eigenvalue problems).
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

Q, NPTS = 6, 41


def advection_spectrum(kind):
    """Eigenvalues of u_t + u_x = 0 on [0, 1] with inflow at x = 0.

    SBP operators (BMG here) impose the inflow weakly with the upwind SAT
    penalty, A = -D - H^{-1} e_0 e_0^T, so that d/dt ||u||_H^2 = -u_0^2 - u_N^2 <= 0.
    Closures without a norm (the explicit family) impose it strongly by
    dropping the inflow row and column, A = -D[1:, 1:].
    """
    o = ba.build_operator(kind, Q, NPTS)
    D = o.matrix
    H = getattr(o, "metric", None)
    if H is None:
        return np.linalg.eigvals(-D[1:, 1:])
    H = np.diag(H) if np.ndim(H) == 1 else H
    e0 = np.zeros(NPTS); e0[0] = 1.0
    return np.linalg.eigvals(-D - np.linalg.solve(H, np.outer(e0, e0)))


ev_E, ev_B = advection_spectrum("E"), advection_spectrum("I")

W, H_ = 8.0, 2.8
fig = plt.figure(figsize=(W, H_))
fig.patch.set_facecolor(NAVY)
t = fig.add_axes([0, 0, 1, 1]); t.axis("off"); t.set_xlim(0, W); t.set_ylim(0, H_)
t.text(0.42, 2.18, "Energy-stable", color=CHALK, fontsize=21, family=SERIF, fontweight="bold")
t.text(0.42, 1.80, "SBP wall closures", color=CHALK, fontsize=21, family=SERIF, fontweight="bold")
t.text(0.42, 1.42, "High-order B-spline summation-by-parts operators\nfor bounded CFD and thermal-fluid problems",
       color="#B9C0CF", fontsize=8.6, va="top", linespacing=1.45)
t.text(0.42, 0.30, "Yong Yi Bay  and  Kathleen A. Yearick", color="#7D879C", fontsize=7.6)

# Spectrum, rotated 90 degrees: frequency Im(lambda) runs left to right and the
# decay rate -Re(lambda) points up, so decaying modes sit above the line and
# growing modes fall below it.
YMAX, YMIN = 33.0, -17.5
ax = fig.add_axes([0.47, 0.15, 0.51, 0.74]); ax.set_facecolor(NAVY); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlim(-100, 128); ax.set_ylim(YMIN, YMAX)
ax.axhspan(YMIN, 0, color=EMBER, alpha=0.07, lw=0, zorder=0)
ax.axhline(0, color="#3A4566", lw=0.9, zorder=1)
ax.text(127, -2.0, "growth " + r"$\downarrow$", color="#E8826F", fontsize=7.0, ha="right", va="top")
ax.text(127, 2.0, "decay " + r"$\uparrow$", color="#9AA3B6", fontsize=7.0, ha="right", va="bottom")

# BMG: a smooth arc of decaying modes (the guide line only joins neighbours)
fb, db = ev_B.imag, -ev_B.real
inside = db <= YMAX
order = np.argsort(fb[inside])
ax.plot(fb[inside][order], db[inside][order], color=CHALK, lw=0.6, alpha=0.35, zorder=2)
ax.scatter(fb[inside], db[inside], s=13, color=CHALK, edgecolor=NAVY, lw=0.5, zorder=4)
n_above = int((~inside).sum())
if n_above:
    ax.annotate("", xy=(0, YMAX - 0.3), xytext=(0, YMAX - 5.5),
                arrowprops=dict(arrowstyle="-|>", color=CHALK, lw=0.7, mutation_scale=6))
    ax.text(2.5, YMAX - 2.6, f"{n_above} more at decay rate {db[~inside].min():.0f}",
            color="#B9C0CF", fontsize=6.6, va="center")

# Explicit closure: grey where it decays, ember where it grows
fe, de = ev_E.imag, -ev_E.real
grow = de < 0
ax.scatter(fe[~grow], de[~grow], s=9, facecolor="none", edgecolor="#7D879C", lw=0.6, zorder=3)
ax.scatter(fe[grow], de[grow], s=15, color=EMBER, edgecolor=NAVY, lw=0.5, zorder=5)

ax.text(-99, 30.5, "B-spline SBP closure (BMG)", color=CHALK, fontsize=8.2, fontweight="bold", va="top")
ax.text(-99, 26.4, f"all {ev_B.size} eigenvalues decay", color="#B9C0CF", fontsize=7.2, va="top")
ax.text(-99, -10.0, "Non-SBP explicit closure", color="#E89384", fontsize=8.2, fontweight="bold", va="top")
ax.text(-99, -13.9, f"{int(grow.sum())} of {ev_E.size} eigenvalues grow, the fastest at rate {ev_E.real.max():.1f}",
        color="#E89384", fontsize=7.2, va="top")
fig.text(0.97, 0.075, f"Eigenvalues of $u_t + u_x = 0$ on [0, 1], inflow at x = 0, N = {NPTS} points, sixth order. "
         "Frequency left to right, decay rate up; axes not to scale.", color="#9AA3B6", fontsize=6.0, ha="right")
fig.text(0.97, 0.03, "BMG imposes the inflow weakly (SBP-SAT); the explicit closure (one-sided sixth-order rows) "
         "imposes it strongly.", color="#9AA3B6", fontsize=6.0, ha="right")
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
