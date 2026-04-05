"""
heat-equation-2d / visualize.py
===============================
Publication-quality visualisation utilities for 2-D temperature fields.

Generates:
  • steady-state heatmaps with obstacle outline
  • transient evolution montages
  • grid-convergence plots

Author  : Amedeo Natali, Simone Marchese — DHN (Differential Hub Numerics)
License : MIT
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")                    # headless backend
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from mpl_toolkits.axes_grid1 import make_axes_locatable
from typing import Optional, List

# ---------------------------------------------------------------------------
#  Style defaults
# ---------------------------------------------------------------------------
_STYLE = {
    "figure.facecolor": "#0e1117",
    "axes.facecolor":   "#0e1117",
    "text.color":       "#c9d1d9",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "axes.edgecolor":   "#30363d",
    "grid.color":       "#21262d",
    "font.family":      "monospace",
    "font.size":        10,
}

def _apply_style():
    plt.rcParams.update(_STYLE)


# ---------------------------------------------------------------------------
#  Steady-state heatmap
# ---------------------------------------------------------------------------

def plot_steady_field(
    T: np.ndarray,
    domain,
    obstacle=None,
    title: str = "Steady-State Temperature Field",
    cmap: str = "inferno",
    filename: Optional[str] = None,
    dpi: int = 200,
    show_grid_lines: bool = False,
):
    """
    Plot a 2-D temperature field as a high-quality heatmap.

    Parameters
    ----------
    T        : (Nx, Ny) temperature array
    domain   : Domain dataclass (provides .x, .y)
    obstacle : Obstacle dataclass or None
    title    : figure title
    cmap     : Matplotlib colormap name
    filename : if given, save to this path (PNG)
    """
    _apply_style()
    X, Y = domain.meshgrid()

    fig, ax = plt.subplots(figsize=(9, 7))

    # main heatmap
    pcm = ax.pcolormesh(
        X, Y, T,
        cmap=cmap,
        shading="gouraud",
        rasterized=True,
    )

    # colorbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.12)
    cbar = fig.colorbar(pcm, cax=cax)
    cbar.set_label("Temperature  [K]", fontsize=10, labelpad=10)
    cbar.ax.tick_params(labelsize=8)

    # obstacle outline
    if obstacle is not None:
        from matplotlib.patches import Rectangle
        rect = Rectangle(
            (obstacle.x0, obstacle.y0),
            obstacle.x1 - obstacle.x0,
            obstacle.y1 - obstacle.y0,
            linewidth=1.5,
            edgecolor="#58a6ff",
            facecolor="none",
            linestyle="--",
            label=f"Obstacle  T={obstacle.temperature} K"
            if obstacle.kind == "isothermal" else "Obstacle (adiabatic)",
        )
        ax.add_patch(rect)
        ax.legend(loc="upper right", fontsize=8,
                  facecolor="#161b22", edgecolor="#30363d",
                  labelcolor="#c9d1d9")

    # iso-contours
    levels = np.linspace(T.min(), T.max(), 12)
    ax.contour(X, Y, T, levels=levels, colors="#ffffff", linewidths=0.3, alpha=0.35)

    ax.set_xlabel("x  [m]")
    ax.set_ylabel("y  [m]")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    ax.set_aspect("equal")

    fig.tight_layout()
    if filename:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"[vis] saved → {filename}")
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Transient evolution montage
# ---------------------------------------------------------------------------

def plot_transient_montage(
    result: dict,
    indices: Optional[List[int]] = None,
    n_panels: int = 6,
    cmap: str = "inferno",
    filename: Optional[str] = None,
    dpi: int = 200,
):
    """
    Create a montage of snapshots from a transient simulation.

    Parameters
    ----------
    result   : dict returned by HeatSolver2D.solve()
    indices  : explicit snapshot indices to show (overrides n_panels)
    n_panels : number of panels (equally spaced) if indices is None
    """
    _apply_style()
    fields = result["fields"]
    times  = result["times"]
    dom    = result["domain"]
    X, Y   = dom.meshgrid()

    if indices is None:
        step = max(1, (len(fields) - 1) // (n_panels - 1))
        indices = list(range(0, len(fields), step))
        if indices[-1] != len(fields) - 1:
            indices.append(len(fields) - 1)
        indices = indices[:n_panels]

    n = len(indices)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.2, nrows * 3.5))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    vmin = min(fields[i].min() for i in indices)
    vmax = max(fields[i].max() for i in indices)

    for ax_idx, snap_idx in enumerate(indices):
        ax = axes[ax_idx]
        T = fields[snap_idx]
        pcm = ax.pcolormesh(X, Y, T, cmap=cmap, shading="gouraud",
                            vmin=vmin, vmax=vmax, rasterized=True)
        ax.set_title(f"t = {times[snap_idx]:.3f} s", fontsize=9)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)

    # hide unused axes
    for ax_idx in range(len(indices), len(axes)):
        axes[ax_idx].set_visible(False)

    fig.subplots_adjust(right=0.88, hspace=0.35, wspace=0.25)
    cax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(pcm, cax=cax)
    cbar.set_label("T [K]", fontsize=9)
    cbar.ax.tick_params(labelsize=7)

    fig.suptitle("Transient Heat Conduction — Evolution",
                 fontsize=13, fontweight="bold", y=0.98, color="#c9d1d9")

    if filename:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"[vis] saved → {filename}")
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Grid-convergence study
# ---------------------------------------------------------------------------

def plot_convergence(
    grid_sizes: List[int],
    errors: List[float],
    reference_order: float = 2.0,
    filename: Optional[str] = None,
    dpi: int = 200,
):
    """
    Log–log plot of spatial discretisation error vs grid spacing,
    with a reference slope for the expected convergence order.
    """
    _apply_style()
    h = [1.0 / (n - 1) for n in grid_sizes]

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.loglog(h, errors, "o-", color="#58a6ff", markersize=7,
              linewidth=1.8, label="Measured error")

    # reference slope
    h_ref = np.array([h[0], h[-1]])
    e_ref = errors[0] * (h_ref / h_ref[0]) ** reference_order
    ax.loglog(h_ref, e_ref, "--", color="#f97316", linewidth=1.2,
              label=f"O(h^{reference_order:.0f}) reference")

    ax.set_xlabel("Grid spacing  h = Δx = Δy")
    ax.set_ylabel("L∞ error  (vs. finest grid)")
    ax.set_title("Spatial Convergence Study", fontsize=13,
                 fontweight="bold", pad=12)
    ax.legend(fontsize=9, facecolor="#161b22", edgecolor="#30363d",
              labelcolor="#c9d1d9")
    ax.grid(True, which="both", alpha=0.2)

    fig.tight_layout()
    if filename:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"[vis] saved → {filename}")
    plt.close(fig)
