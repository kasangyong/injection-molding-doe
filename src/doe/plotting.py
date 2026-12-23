"""Shared matplotlib style for static report figures (light mode only).

Categorical slots follow the dataviz reference palette in fixed order. Figures carry a headline
(the finding, bold) and a subtitle (what is plotted), quiet axes, y-gridlines only and a source line.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#9c9c9c"
LIGHT = "#d9d9d9"
LABEL_COLOR = {"G": "#00b894", "Y": "#f2a600", "R": "#ec4647"}
SOURCE = "데이터: Pérez-González 외 (2026) Zenodo 10.5281/zenodo.20309380 · CC BY 4.0"


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Malgun Gothic", "Segoe UI"],
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.labelcolor": TEXT_2,
            "axes.labelsize": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": TEXT,
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 5,
            "ytick.major.pad": 4,
            "lines.linewidth": 1.6,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "figure.dpi": 110,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.25,
        }
    )


def headline(fig: plt.Figure, title: str, sub: str | None = None, finding: str | None = None) -> None:
    """Chart name as the bold title, the finding as a dark "결과:" line, what is plotted as a grey line.
    Placed above the content on save."""
    fig._doe_head = (title, sub, finding)  # type: ignore[attr-defined]


def source(fig: plt.Figure, note: str | None = None) -> None:
    """Source line (and an optional note) under the content. Placed on save."""
    fig._doe_source = f"{note}\n{SOURCE}" if note else SOURCE  # type: ignore[attr-defined]


def _place(fig: plt.Figure) -> None:
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())  # type: ignore[attr-defined]  # Agg canvas
    w, h = fig.get_figwidth(), fig.get_figheight()
    x0 = bb.x0 / w
    head = getattr(fig, "_doe_head", None)
    if head:
        title, sub, finding = head
        y = (bb.y1 + 0.12) / h
        if sub:
            fig.text(x0, y, sub, fontsize=9.5, color=TEXT_2, ha="left", va="bottom")
            y += 0.26 / h
        if finding:
            fig.text(x0, y, f"결과: {finding}", fontsize=10.5, color=TEXT, ha="left", va="bottom")
            y += 0.30 / h
        fig.text(x0, y, title, fontsize=14, weight="bold", color=TEXT, ha="left", va="bottom")
    src = getattr(fig, "_doe_source", None)
    if src:
        fig.text(x0, (bb.y0 - 0.12) / h, src, fontsize=7.5, color=TEXT_2, ha="left", va="top", linespacing=1.5)


def save(fig: plt.Figure, path: Path, dpi: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _place(fig)
    fig.savefig(path, dpi=dpi or plt.rcParams["savefig.dpi"])
    plt.close(fig)
