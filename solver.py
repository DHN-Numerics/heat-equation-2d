"""
heat-equation-2d / solver.py
============================
Finite-difference solver for the 2D unsteady heat equation

    ∂T/∂t = α ∇²T + Q(x,y)

using an implicit Crank–Nicolson scheme (θ = 0.5) on a uniform
Cartesian grid.  Supports mixed Dirichlet / Neumann boundary
conditions and an optional rectangular obstacle (internal adiabatic
or isothermal body).

Spatial discretisation : 2nd-order central differences
Time integration      : Crank–Nicolson (unconditionally stable)
Linear system         : scipy.sparse.linalg.spsolve  (direct, SuperLU)

Author  : Amedeo Natali, Simone Marchese — DHN (Differential Hub Numerics)
License : MIT
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


# ---------------------------------------------------------------------------
#  Domain & physical parameters
# ---------------------------------------------------------------------------

@dataclass
class Domain:
    """Rectangular computational domain [0, Lx] × [0, Ly]."""
    Lx: float = 1.0
    Ly: float = 1.0
    Nx: int = 101          # grid points in x (including boundaries)
    Ny: int = 101          # grid points in y (including boundaries)

    @property
    def dx(self) -> float:
        return self.Lx / (self.Nx - 1)

    @property
    def dy(self) -> float:
        return self.Ly / (self.Ny - 1)

    @property
    def x(self) -> np.ndarray:
        return np.linspace(0, self.Lx, self.Nx)

    @property
    def y(self) -> np.ndarray:
        return np.linspace(0, self.Ly, self.Ny)

    def meshgrid(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x, self.y, indexing="ij")


@dataclass
class PhysicalParams:
    """Material and source-term parameters."""
    alpha: float = 1.0e-4          # thermal diffusivity  [m²/s]
    source: Optional[Callable] = None   # Q(x, y) volumetric heat source


# ---------------------------------------------------------------------------
#  Boundary conditions
# ---------------------------------------------------------------------------

@dataclass
class BoundaryConditions:
    """
    Per-face boundary conditions.

    Each face is a dict:
        {"type": "dirichlet", "value": <float or callable(y)>}
        {"type": "neumann",   "flux":  <float>}           (outward normal flux)

    Faces: left (x=0), right (x=Lx), bottom (y=0), top (y=Ly).
    """
    left:   dict = field(default_factory=lambda: {"type": "dirichlet", "value": 0.0})
    right:  dict = field(default_factory=lambda: {"type": "dirichlet", "value": 0.0})
    bottom: dict = field(default_factory=lambda: {"type": "dirichlet", "value": 0.0})
    top:    dict = field(default_factory=lambda: {"type": "dirichlet", "value": 0.0})


# ---------------------------------------------------------------------------
#  Obstacle (optional internal body)
# ---------------------------------------------------------------------------

@dataclass
class Obstacle:
    """
    Rectangular internal obstacle.

    The obstacle occupies the cells whose centres fall inside
    [x0, x1] × [y0, y1].  It can be isothermal (fixed T) or
    adiabatic (zero-flux, effectively masked from the solve).
    """
    x0: float = 0.3
    x1: float = 0.5
    y0: float = 0.3
    y1: float = 0.5
    kind: str = "isothermal"       # "isothermal" | "adiabatic"
    temperature: float = 500.0     # used only when kind == "isothermal"


# ---------------------------------------------------------------------------
#  Solver
# ---------------------------------------------------------------------------

class HeatSolver2D:
    """
    Crank–Nicolson solver for the 2D heat equation on a uniform grid.

    Usage
    -----
    >>> sol = HeatSolver2D(domain, params, bc)
    >>> sol.set_initial_condition(T0)        # 2-D array or scalar
    >>> snapshots = sol.solve(t_end=1.0, dt=1e-3, save_every=100)
    """

    def __init__(
        self,
        domain: Domain,
        params: PhysicalParams,
        bc: BoundaryConditions,
        obstacle: Optional[Obstacle] = None,
        theta: float = 0.5,
    ):
        self.dom = domain
        self.par = params
        self.bc  = bc
        self.obs = obstacle
        self.theta = theta          # 0.5 → Crank–Nicolson

        self.Nx = domain.Nx
        self.Ny = domain.Ny
        self.N  = self.Nx * self.Ny        # total unknowns (flat)

        # --- grid spacings & Fourier numbers ---
        self.dx = domain.dx
        self.dy = domain.dy
        self.rx = params.alpha / self.dx**2
        self.ry = params.alpha / self.dy**2

        # --- obstacle mask (True = obstacle cell) ---
        self.obs_mask = np.zeros((self.Nx, self.Ny), dtype=bool)
        if obstacle is not None:
            X, Y = domain.meshgrid()
            self.obs_mask = (
                (X >= obstacle.x0) & (X <= obstacle.x1) &
                (Y >= obstacle.y0) & (Y <= obstacle.y1)
            )

        # --- initial field ---
        self.T = np.zeros((self.Nx, self.Ny))

        # --- source term on the grid ---
        if params.source is not None:
            X, Y = domain.meshgrid()
            self.Q = params.source(X, Y)
        else:
            self.Q = np.zeros((self.Nx, self.Ny))

    # ---- helpers ----------------------------------------------------------

    def _ij_to_k(self, i: int, j: int) -> int:
        """Map 2-D index (i, j) → flat index k (row-major)."""
        return i * self.Ny + j

    def set_initial_condition(self, T0) -> None:
        """Set initial temperature field.  Accepts scalar or (Nx, Ny) array."""
        if np.isscalar(T0):
            self.T[:] = T0
        else:
            self.T[:] = np.asarray(T0)

    # ---- matrix assembly --------------------------------------------------

    def _build_system(self, dt: float):
        """
        Build the sparse LHS (A) and partial RHS operator (B) for one
        Crank–Nicolson time-step:

            A · T^{n+1} = B · T^n + dt · Q

        Both A and B are  N×N  sparse matrices (CSR).
        """
        th  = self.theta
        rx  = self.rx * dt
        ry  = self.ry * dt
        Nx, Ny = self.Nx, self.Ny
        N = self.N

        # pre-allocate COO lists
        rows, cols, vals_A, vals_B = [], [], [], []

        def _append(i_row, i_col, va, vb):
            rows.append(i_row)
            cols.append(i_col)
            vals_A.append(va)
            vals_B.append(vb)

        for i in range(Nx):
            for j in range(Ny):
                k = self._ij_to_k(i, j)

                # --- boundary or obstacle → identity row ---
                on_boundary = (i == 0 or i == Nx-1 or j == 0 or j == Ny-1)
                in_obstacle = self.obs_mask[i, j]

                if on_boundary or in_obstacle:
                    _append(k, k, 1.0, 1.0)
                    continue

                # --- interior point: Crank–Nicolson stencil ---
                # diagonal
                diag_A =  1.0 + th * 2.0 * (rx + ry)
                diag_B =  1.0 - (1.0 - th) * 2.0 * (rx + ry)
                _append(k, k, diag_A, diag_B)

                # x-neighbours
                for di in (-1, 1):
                    kn = self._ij_to_k(i + di, j)
                    _append(k, kn, -th * rx, (1.0 - th) * rx)

                # y-neighbours
                for dj in (-1, 1):
                    kn = self._ij_to_k(i, j + dj)
                    _append(k, kn, -th * ry, (1.0 - th) * ry)

        rows = np.array(rows, dtype=np.int32)
        cols = np.array(cols, dtype=np.int32)
        A = sparse.coo_matrix((vals_A, (rows, cols)), shape=(N, N)).tocsr()
        B = sparse.coo_matrix((vals_B, (rows, cols)), shape=(N, N)).tocsr()
        return A, B

    # ---- boundary enforcement ---------------------------------------------

    def _apply_bc(self, rhs: np.ndarray) -> np.ndarray:
        """
        Write boundary values / ghost-cell corrections into the flat
        RHS vector *in-place* and return it.
        """
        T2d = rhs.reshape(self.Nx, self.Ny)
        Nx, Ny = self.Nx, self.Ny

        # LEFT (i = 0)
        bc = self.bc.left
        if bc["type"] == "dirichlet":
            val = bc["value"]
            if callable(val):
                T2d[0, :] = val(self.dom.y)
            else:
                T2d[0, :] = val
        else:  # neumann
            T2d[0, :] = T2d[1, :] - bc["flux"] * self.dx

        # RIGHT (i = Nx-1)
        bc = self.bc.right
        if bc["type"] == "dirichlet":
            val = bc["value"]
            if callable(val):
                T2d[-1, :] = val(self.dom.y)
            else:
                T2d[-1, :] = val
        else:
            T2d[-1, :] = T2d[-2, :] + bc["flux"] * self.dx

        # BOTTOM (j = 0)
        bc = self.bc.bottom
        if bc["type"] == "dirichlet":
            val = bc["value"]
            if callable(val):
                T2d[:, 0] = val(self.dom.x)
            else:
                T2d[:, 0] = val
        else:
            T2d[:, 0] = T2d[:, 1] - bc["flux"] * self.dy

        # TOP (j = Ny-1)
        bc = self.bc.top
        if bc["type"] == "dirichlet":
            val = bc["value"]
            if callable(val):
                T2d[:, -1] = val(self.dom.x)
            else:
                T2d[:, -1] = val
        else:
            T2d[:, -1] = T2d[:, -2] + bc["flux"] * self.dy

        # OBSTACLE
        if self.obs is not None and self.obs.kind == "isothermal":
            T2d[self.obs_mask] = self.obs.temperature

        return T2d.ravel()

    # ---- time integration -------------------------------------------------

    def solve(
        self,
        t_end: float,
        dt: float,
        save_every: int = 1,
        verbose: bool = True,
    ) -> dict:
        """
        Advance the solution from t=0 to t=t_end.

        Parameters
        ----------
        t_end      : final time  [s]
        dt         : time-step   [s]
        save_every : store a snapshot every *save_every* steps
        verbose    : print progress

        Returns
        -------
        dict with keys:
            "times"      – list of snapshot times
            "fields"     – list of (Nx, Ny) arrays
            "domain"     – the Domain object
            "dx", "dy"   – grid spacings
        """
        n_steps = int(np.ceil(t_end / dt))
        dt = t_end / n_steps          # adjust so last step lands exactly

        if verbose:
            print(f"[HeatSolver2D] Nx={self.Nx}, Ny={self.Ny}, "
                  f"dt={dt:.2e}, steps={n_steps}")

        # build operators (constant dt)
        A, B = self._build_system(dt)

        # initial snapshot
        snapshots_T = [self.T.copy()]
        snapshots_t = [0.0]

        T_flat = self.T.ravel().copy()

        for n in range(1, n_steps + 1):
            # explicit part
            rhs = B.dot(T_flat) + dt * self.Q.ravel()

            # enforce BCs on rhs
            rhs = self._apply_bc(rhs)

            # implicit solve
            T_flat = spsolve(A, rhs)

            # enforce BCs on solution (safety)
            T_flat = self._apply_bc(T_flat)

            self.T[:] = T_flat.reshape(self.Nx, self.Ny)

            if n % save_every == 0 or n == n_steps:
                snapshots_T.append(self.T.copy())
                snapshots_t.append(n * dt)
                if verbose and n % max(1, n_steps // 10) == 0:
                    print(f"  step {n:>6d}/{n_steps}  "
                          f"t={n*dt:.4f}  "
                          f"T_max={self.T.max():.2f}")

        return {
            "times":  snapshots_t,
            "fields": snapshots_T,
            "domain": self.dom,
            "dx": self.dx,
            "dy": self.dy,
        }


# ---------------------------------------------------------------------------
#  Steady-state solver (direct, for reference / validation)
# ---------------------------------------------------------------------------

def solve_steady(
    domain: Domain,
    params: PhysicalParams,
    bc: BoundaryConditions,
    obstacle: Optional[Obstacle] = None,
) -> np.ndarray:
    """
    Solve the steady-state Laplace/Poisson problem

        α ∇²T + Q = 0

    by assembling and solving the full linear system directly.
    Returns the temperature field as an (Nx, Ny) array.
    """
    Nx, Ny = domain.Nx, domain.Ny
    N = Nx * Ny
    dx, dy = domain.dx, domain.dy

    obs_mask = np.zeros((Nx, Ny), dtype=bool)
    if obstacle is not None:
        X, Y = domain.meshgrid()
        obs_mask = (
            (X >= obstacle.x0) & (X <= obstacle.x1) &
            (Y >= obstacle.y0) & (Y <= obstacle.y1)
        )

    if params.source is not None:
        X, Y = domain.meshgrid()
        Q = params.source(X, Y)
    else:
        Q = np.zeros((Nx, Ny))

    def ij2k(i, j):
        return i * Ny + j

    rows, cols, vals = [], [], []
    rhs = np.zeros(N)

    # helper: determine BC info for a boundary cell
    def _bc_for_face(i, j):
        """Return (bc_dict, face) for a boundary cell."""
        # corners: prioritise x-faces (left/right) over y-faces
        if i == 0:       return bc.left,   "left"
        if i == Nx - 1:  return bc.right,  "right"
        if j == 0:       return bc.bottom, "bottom"
        if j == Ny - 1:  return bc.top,    "top"
        return None, None

    cx = params.alpha / dx**2
    cy = params.alpha / dy**2

    for i in range(Nx):
        for j in range(Ny):
            k = ij2k(i, j)
            on_boundary = (i == 0 or i == Nx-1 or j == 0 or j == Ny-1)
            in_obs = obs_mask[i, j]

            if in_obs:
                rows.append(k); cols.append(k); vals.append(1.0)
                if obstacle is not None and obstacle.kind == "isothermal":
                    rhs[k] = obstacle.temperature
                continue

            if on_boundary:
                bcd, face = _bc_for_face(i, j)
                if bcd["type"] == "dirichlet":
                    rows.append(k); cols.append(k); vals.append(1.0)
                    v = bcd["value"]
                    if face in ("left", "right"):
                        rhs[k] = v(domain.y[j]) if callable(v) else v
                    else:
                        rhs[k] = v(domain.x[i]) if callable(v) else v
                else:
                    # Neumann: ∂T/∂n = flux
                    # Discretise as  T_boundary - T_interior = flux * h
                    # → row:  T_boundary - T_interior_neighbour = flux * h
                    rows.append(k); cols.append(k); vals.append(1.0)
                    flux = bcd.get("flux", 0.0)
                    if face == "left":
                        rows.append(k); cols.append(ij2k(1, j)); vals.append(-1.0)
                        rhs[k] = -flux * dx
                    elif face == "right":
                        rows.append(k); cols.append(ij2k(Nx-2, j)); vals.append(-1.0)
                        rhs[k] = flux * dx
                    elif face == "bottom":
                        rows.append(k); cols.append(ij2k(i, 1)); vals.append(-1.0)
                        rhs[k] = -flux * dy
                    elif face == "top":
                        rows.append(k); cols.append(ij2k(i, Ny-2)); vals.append(-1.0)
                        rhs[k] = flux * dy
                continue

            # interior point
            rows.append(k); cols.append(k);             vals.append(-2*cx - 2*cy)
            rows.append(k); cols.append(ij2k(i-1, j));  vals.append(cx)
            rows.append(k); cols.append(ij2k(i+1, j));  vals.append(cx)
            rows.append(k); cols.append(ij2k(i, j-1));  vals.append(cy)
            rows.append(k); cols.append(ij2k(i, j+1));  vals.append(cy)

            rhs[k] = -Q[i, j]

    A = sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
    T_flat = spsolve(A, rhs)
    return T_flat.reshape(Nx, Ny)
