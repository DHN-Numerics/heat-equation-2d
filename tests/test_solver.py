"""
heat-equation-2d / tests / test_solver.py
==========================================
Basic regression and correctness tests for the 2-D heat solver.

Run:
    python -m pytest tests/ -v
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from solver import (
    Domain, PhysicalParams, BoundaryConditions, Obstacle,
    HeatSolver2D, solve_steady,
)


def test_steady_uniform_bc():
    """If all boundaries are at the same temperature and no source,
    the steady-state field should be uniform."""
    dom = Domain(Lx=1.0, Ly=1.0, Nx=21, Ny=21)
    bc  = BoundaryConditions(
        left={"type": "dirichlet", "value": 350.0},
        right={"type": "dirichlet", "value": 350.0},
        bottom={"type": "dirichlet", "value": 350.0},
        top={"type": "dirichlet", "value": 350.0},
    )
    T = solve_steady(dom, PhysicalParams(alpha=1.0), bc)
    assert np.allclose(T, 350.0, atol=1e-10), f"max deviation = {np.max(np.abs(T - 350.0))}"


def test_steady_linear_gradient():
    """Linear temperature gradient between left (T=0) and right (T=1).
    With insulated top/bottom the exact solution is T(x) = x / Lx."""
    dom = Domain(Lx=1.0, Ly=1.0, Nx=41, Ny=41)
    bc = BoundaryConditions(
        left={"type": "dirichlet", "value": 0.0},
        right={"type": "dirichlet", "value": 1.0},
        bottom={"type": "neumann", "flux": 0.0},
        top={"type": "neumann", "flux": 0.0},
    )
    T = solve_steady(dom, PhysicalParams(alpha=1.0), bc)
    X, _ = dom.meshgrid()
    T_exact = X / dom.Lx
    err = np.max(np.abs(T[1:-1, 1:-1] - T_exact[1:-1, 1:-1]))
    assert err < 1e-8, f"L∞ interior error = {err}"


def test_convergence_order():
    """Manufactured-solution test: verify that the spatial
    discretisation error decreases at O(h²)."""
    alpha = 1.0

    def source(X, Y):
        return alpha * 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)

    def exact(X, Y):
        return np.sin(np.pi * X) * np.sin(np.pi * Y)

    errors = []
    for Ns in [21, 41, 81]:
        dom = Domain(Lx=1.0, Ly=1.0, Nx=Ns, Ny=Ns)
        T = solve_steady(dom, PhysicalParams(alpha=alpha, source=source),
                         BoundaryConditions())
        X, Y = dom.meshgrid()
        errors.append(np.max(np.abs(T - exact(X, Y))))

    # check order ≈ 2
    order = np.log(errors[0] / errors[1]) / np.log(2)
    assert order > 1.8, f"observed order = {order:.2f}, expected ≈ 2"


def test_transient_reaches_steady():
    """Run transient long enough — should match the steady-state solution."""
    dom = Domain(Lx=1.0, Ly=1.0, Nx=31, Ny=31)
    bc = BoundaryConditions(
        left={"type": "dirichlet", "value": 500.0},
        right={"type": "dirichlet", "value": 300.0},
        bottom={"type": "neumann", "flux": 0.0},
        top={"type": "neumann", "flux": 0.0},
    )
    params = PhysicalParams(alpha=1e-2)

    T_ss = solve_steady(dom, params, bc)

    solver = HeatSolver2D(dom, params, bc)
    solver.set_initial_condition(300.0)
    result = solver.solve(t_end=50.0, dt=0.05, save_every=1000, verbose=False)
    T_trans = result["fields"][-1]

    err = np.max(np.abs(T_trans[1:-1, 1:-1] - T_ss[1:-1, 1:-1]))
    assert err < 2.0, f"Transient → steady mismatch: L∞ = {err:.4f}"


def test_obstacle_isothermal():
    """Obstacle cells should hold the prescribed temperature."""
    dom = Domain(Lx=1.0, Ly=1.0, Nx=41, Ny=41)
    obs = Obstacle(x0=0.3, x1=0.7, y0=0.3, y1=0.7,
                   kind="isothermal", temperature=999.0)
    bc = BoundaryConditions(
        left={"type": "dirichlet", "value": 300.0},
        right={"type": "dirichlet", "value": 300.0},
        bottom={"type": "dirichlet", "value": 300.0},
        top={"type": "dirichlet", "value": 300.0},
    )
    T = solve_steady(dom, PhysicalParams(alpha=1.0), bc, obs)

    X, Y = dom.meshgrid()
    mask = (X >= obs.x0) & (X <= obs.x1) & (Y >= obs.y0) & (Y <= obs.y1)
    assert np.allclose(T[mask], 999.0, atol=1e-10)
