#!/usr/bin/env python3
"""
heat-equation-2d / main.py
===========================
Demo driver — runs three showcases and saves publication-quality figures
into the ``results/`` directory.

Showcase 1 :  Steady-state conduction with isothermal obstacle
              (heated block inside a cooled rectangular domain)

Showcase 2 :  Transient heating — cold plate with a hot source switching on

Showcase 3 :  Spatial convergence study — verifies 2nd-order accuracy of
              the Crank–Nicolson scheme against a manufactured solution.

Run:
    python main.py

Author  : Amedeo Natali, Simone Marchese — DHN (Differential Hub Numerics)
License : MIT
"""

import numpy as np
from solver import (
    Domain, PhysicalParams, BoundaryConditions, Obstacle,
    HeatSolver2D, solve_steady,
)
from visualize import (
    plot_steady_field, plot_transient_montage, plot_convergence,
)


# ===================================================================
#  Showcase 1 — Steady-state with obstacle
# ===================================================================
def showcase_steady():
    print("\n" + "=" * 60)
    print("  Showcase 1 :  Steady-State Conduction with Obstacle")
    print("=" * 60)

    domain = Domain(Lx=1.0, Ly=1.0, Nx=201, Ny=201)

    # Boundary conditions: hot left wall, cold right wall,
    # insulated top/bottom
    bc = BoundaryConditions(
        left   = {"type": "dirichlet", "value": 600.0},     # hot wall
        right  = {"type": "dirichlet", "value": 300.0},     # cold wall
        bottom = {"type": "neumann",   "flux":  0.0},       # insulated
        top    = {"type": "neumann",   "flux":  0.0},       # insulated
    )

    # Internal obstacle — isothermal block (e.g. a heated component)
    obstacle = Obstacle(
        x0=0.35, x1=0.65,
        y0=0.30, y1=0.70,
        kind="isothermal",
        temperature=500.0,
    )

    params = PhysicalParams(alpha=1.0e-4)

    T = solve_steady(domain, params, bc, obstacle)

    print(f"  T_min = {T.min():.1f} K   T_max = {T.max():.1f} K")

    plot_steady_field(
        T, domain, obstacle,
        title="Steady-State Temperature — Obstacle at 500 K",
        filename="results/steady_state_obstacle.png",
    )


# ===================================================================
#  Showcase 2 — Transient heating
# ===================================================================
def showcase_transient():
    print("\n" + "=" * 60)
    print("  Showcase 2 :  Transient Heating (Gaussian source)")
    print("=" * 60)

    domain = Domain(Lx=1.0, Ly=1.0, Nx=81, Ny=81)

    # localised Gaussian heat source at the centre
    def source(X, Y):
        r2 = (X - 0.5)**2 + (Y - 0.5)**2
        return 5e4 * np.exp(-r2 / 0.01)

    params = PhysicalParams(alpha=2.0e-4, source=source)

    bc = BoundaryConditions(
        left   = {"type": "dirichlet", "value": 300.0},
        right  = {"type": "dirichlet", "value": 300.0},
        bottom = {"type": "dirichlet", "value": 300.0},
        top    = {"type": "dirichlet", "value": 300.0},
    )

    solver = HeatSolver2D(domain, params, bc)
    solver.set_initial_condition(300.0)    # uniform cold start

    result = solver.solve(t_end=0.3, dt=1e-3, save_every=30)

    print(f"  Final T_max = {result['fields'][-1].max():.1f} K")

    plot_transient_montage(
        result,
        n_panels=6,
        filename="results/transient_evolution.png",
    )


# ===================================================================
#  Showcase 3 — Grid-convergence study
# ===================================================================
def showcase_convergence():
    print("\n" + "=" * 60)
    print("  Showcase 3 :  Spatial Convergence Study")
    print("=" * 60)

    # Manufactured solution:  T(x,y) = sin(πx) sin(πy)
    # ⇒  ∇²T = -2π² sin(πx) sin(πy)
    # ⇒  source Q = α · 2π² sin(πx) sin(πy)  to satisfy  α∇²T + Q = 0
    alpha = 1.0

    def source(X, Y):
        return alpha * 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)

    def exact(X, Y):
        return np.sin(np.pi * X) * np.sin(np.pi * Y)

    grid_sizes = [11, 21, 41, 81, 161]
    errors = []

    for Ns in grid_sizes:
        dom = Domain(Lx=1.0, Ly=1.0, Nx=Ns, Ny=Ns)
        par = PhysicalParams(alpha=alpha, source=source)
        bc  = BoundaryConditions()  # all Dirichlet = 0

        T_num = solve_steady(dom, par, bc)
        X, Y  = dom.meshgrid()
        T_ex  = exact(X, Y)

        err = np.max(np.abs(T_num - T_ex))
        errors.append(err)
        print(f"  N={Ns:>4d}   h={dom.dx:.4e}   L∞ error={err:.4e}")

    # compute observed order
    for k in range(1, len(errors)):
        h1 = 1.0 / (grid_sizes[k-1] - 1)
        h2 = 1.0 / (grid_sizes[k] - 1)
        p = np.log(errors[k-1] / errors[k]) / np.log(h1 / h2)
        print(f"  order ({grid_sizes[k-1]:>3d}→{grid_sizes[k]:>3d}): {p:.2f}")

    plot_convergence(
        grid_sizes, errors,
        reference_order=2.0,
        filename="results/convergence_study.png",
    )


# ===================================================================
#  Main
# ===================================================================
if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════╗")
    print("║   DHN — heat-equation-2d  |  Simulation Driver      ║")
    print("╚══════════════════════════════════════════════════════╝")

    showcase_steady()
    showcase_transient()
    showcase_convergence()

    print("\n✓ All results saved in results/")
