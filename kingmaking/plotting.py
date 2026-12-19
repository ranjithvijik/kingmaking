"""
Shared Publication Styling, Okabe-Ito Color Palette, and Vector PDF Export Helpers.
"""

import os
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

COL_BLUE = "#0072B2"
COL_VERMILION = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_AMBER = "#E69F00"
COL_SKY = "#56B4E9"
COL_GRAY = "#666666"
COL_DARK = "#222222"

LS_SOLID = "-"
LS_DASHED = (0, (5.2, 2.4))
LS_DOTTED = (0, (1.3, 1.9))
LS_DASHDOT = (0, (6.0, 2.0, 1.3, 2.0))


def configure_style() -> None:
    """Applies classical serif + STIX math styling with Type-42 vector PDF fonts."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Georgia", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "legend.fontsize": 9.0,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "grid.color": "#E2E2E2",
        "grid.linewidth": 0.75,
        "figure.dpi": 150,
    })


def style_axes(ax) -> None:
    """Despines top/right axes and enables subtle major gridlines above background spans."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(False)
    ax.grid(True, which="major", linestyle="-", color="#E2E2E2", linewidth=0.75, zorder=1)
    ax.tick_params(direction="out", length=3.5, width=0.8, colors="#333333")


def save_figure(fig, basename: str, output_dir: str = OUTPUT_DIR) -> None:
    """Saves both high-resolution PNG (300 DPI) and TrueType-embedded vector PDF."""
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, f"{basename}.png")
    pdf_path = os.path.join(output_dir, f"{basename}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
