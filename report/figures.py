"""Saves residuals.png (Figure 1 of the report) from the runs in main.py
and shows it in a window."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from main import ITERATIVE, SYSTEMS, TOL, iterate

STYLES = {  # colour, marker, label
    "Jacobi": ("#257de0", "o", "Jacobi"),
    "Gauss-Seidel": ("#f47230", "s", "Gauss–Seidel"),
    "SOR": ("#00b894", "^", "SOR (ω = 1.1)"),
}

plt.rcParams.update({"font.family": "Calibri", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999"})
figure, panels = plt.subplots(1, 3, figsize=(6.55, 2.45))

for panel, (name, (A, b)) in zip(panels, SYSTEMS.items()):
    for method, sweep in ITERATIVE.items():
        run = iterate(sweep, A, b)
        colour, marker, label = STYLES[method]
        panel.semilogy(range(1, run.updates + 1), run.history, color=colour,
                       marker=marker, label=label, linewidth=1.8,
                       markersize=5, markeredgecolor="white",
                       markeredgewidth=0.6, markevery=max(1, run.updates // 12))
        if run.status == "converged":      # write the sweep count at the end
            left = name == "P3" and method == "Gauss-Seidel"
            panel.annotate(run.updates, (run.updates, run.residual),
                           xytext=(-5 if left else 5, -3),
                           textcoords="offset points", va="top",
                           ha="right" if left else "left", color="#333333")
    panel.axhline(TOL, color="#666666", linestyle="--", linewidth=1.1)
    panel.set_title(name, fontsize=11, fontweight="bold", color="#1F5F66")
    panel.set_xlabel("sweep k")
    panel.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    panel.grid(True, axis="y", color="#e6e6e6", linewidth=0.7)
    panel.set_axisbelow(True)

panels[0].set_ylabel("residual $r_k$")
panels[0].set_ylim(1e-8, 1e22)
panels[0].text(98, 3e-6, "tolerance $10^{-6}$", ha="right", va="bottom",
               fontsize=9, color="#555555")
for panel in panels[1:]:
    panel.set_ylim(4e-9, 1e2)
panels[1].set_xlim(0, 16)
panels[2].set_xlim(0, 26)
handles, labels = panels[0].get_legend_handles_labels()
figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
              handlelength=1.8, columnspacing=2.2)
figure.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
figure.savefig(HERE / "residuals.png", dpi=300)
figure.set_dpi(180)  # bigger window; at 100 dpi some Calibri labels vanish
plt.show()  # the script ends when the window is closed
