# heat-equation-2d

**Finite-difference solver for the 2D unsteady heat equation with Crank–Nicolson time integration.**

<p align="center">
  <img src="results/steady_state_obstacle.png" width="600" alt="Steady-state temperature field with isothermal obstacle">
</p>

> Developed by [Differential Hub Numerics (DHN)](https://www.dhn-numerics.com) — simulation-driven engineering.

---

## Problem Description

We solve the two-dimensional heat (diffusion) equation on a rectangular domain $\Omega = [0, L_x] \times [0, L_y]$:

$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T + Q(x, y)$$

where:

| Symbol | Description | Unit |
|--------|-------------|------|
| $T(x, y, t)$ | Temperature field | K |
| $\alpha$ | Thermal diffusivity | m²/s |
| $Q(x, y)$ | Volumetric heat source | K/s |
| $\nabla^2$ | Laplacian operator | 1/m² |

The solver supports:
- **Dirichlet** boundary conditions (prescribed temperature)
- **Neumann** boundary conditions (prescribed heat flux)
- **Internal obstacles** (isothermal or adiabatic rectangular bodies)
- **Volumetric heat sources** (arbitrary spatial distribution)

---

## Mathematical Formulation

### Spatial Discretisation

We use **second-order central finite differences** on a uniform Cartesian grid with spacings $\Delta x$ and $\Delta y$:

$$\nabla^2 T \bigg|_{i,j} \approx \frac{T_{i+1,j} - 2T_{i,j} + T_{i-1,j}}{\Delta x^2} + \frac{T_{i,j+1} - 2T_{i,j} + T_{i,j-1}}{\Delta y^2}$$

### Time Integration — Crank–Nicolson Scheme

The Crank–Nicolson method ($\theta = 0.5$) averages explicit and implicit contributions, yielding an **unconditionally stable**, **second-order accurate** scheme in both space and time:

$$T^{n+1}_{i,j} - \frac{\theta \, \Delta t \, \alpha}{(\Delta x)^2} \delta^2_x T^{n+1}_{i,j} - \frac{\theta \, \Delta t \, \alpha}{(\Delta y)^2} \delta^2_y T^{n+1}_{i,j} = T^{n}_{i,j} + \frac{(1-\theta) \, \Delta t \, \alpha}{(\Delta x)^2} \delta^2_x T^{n}_{i,j} + \frac{(1-\theta) \, \Delta t \, \alpha}{(\Delta y)^2} \delta^2_y T^{n}_{i,j} + \Delta t \, Q_{i,j}$$

where $\delta^2_x$ and $\delta^2_y$ denote the standard second-difference operators.

This leads to a sparse linear system $A \, \mathbf{T}^{n+1} = B \, \mathbf{T}^n + \Delta t \, \mathbf{Q}$, solved at each time step using `scipy.sparse.linalg.spsolve` (SuperLU direct solver).

### Boundary Conditions

| Type | Implementation |
|------|---------------|
| **Dirichlet** | $T_{\text{boundary}} = T_{\text{prescribed}}$ — identity row in system matrix |
| **Neumann** | $\partial T / \partial n = q$ — ghost-cell approach: $T_{\text{boundary}} = T_{\text{interior}} + q \cdot \Delta h$ |

### Steady-State Solver

For time-independent problems ($\partial T / \partial t = 0$), the code also provides a direct steady-state solver that assembles and solves $\alpha \nabla^2 T + Q = 0$ in a single linear system.

---

## Repository Structure

```
heat-equation-2d/
├── solver.py           # Core solver: Domain, BCs, HeatSolver2D, solve_steady
├── visualize.py        # Publication-quality plotting utilities
├── main.py             # Demo driver — runs 3 showcases
├── tests/
│   └── test_solver.py  # Unit tests (5 tests)
├── results/
│   ├── steady_state_obstacle.png
│   ├── transient_evolution.png
│   └── convergence_study.png
├── requirements.txt
├── LICENSE             # MIT
└── README.md
```

---

## Installation & Usage

### Requirements

- Python ≥ 3.9
- NumPy ≥ 1.24
- SciPy ≥ 1.10
- Matplotlib ≥ 3.7

```bash
git clone https://github.com/DHN-Numerics/heat-equation-2d.git
cd heat-equation-2d
pip install -r requirements.txt
```

### Run all demos

```bash
python main.py
```

This executes three showcases and saves results to `results/`:

### Use as a library

```python
from solver import Domain, PhysicalParams, BoundaryConditions, Obstacle, HeatSolver2D

# Define domain
domain = Domain(Lx=1.0, Ly=1.0, Nx=101, Ny=101)

# Material properties + optional heat source
params = PhysicalParams(alpha=1e-4)

# Boundary conditions
bc = BoundaryConditions(
    left   = {"type": "dirichlet", "value": 600.0},
    right  = {"type": "dirichlet", "value": 300.0},
    bottom = {"type": "neumann",   "flux":  0.0},
    top    = {"type": "neumann",   "flux":  0.0},
)

# Optional internal obstacle
obstacle = Obstacle(x0=0.3, x1=0.6, y0=0.3, y1=0.7,
                    kind="isothermal", temperature=500.0)

# Solve transient
solver = HeatSolver2D(domain, params, bc, obstacle)
solver.set_initial_condition(300.0)
result = solver.solve(t_end=1.0, dt=1e-3, save_every=100)

# Or solve steady-state directly
from solver import solve_steady
T = solve_steady(domain, params, bc, obstacle)
```

### Run tests

```bash
python -m pytest tests/ -v
```

---

## Results

### Showcase 1 — Steady-State Conduction with Obstacle

Hot left wall (600 K), cold right wall (300 K), insulated top/bottom. An isothermal rectangular obstacle (500 K) sits in the centre, distorting the temperature field.

<p align="center">
  <img src="results/steady_state_obstacle.png" width="550">
</p>

### Showcase 2 — Transient Heating

Cold plate (300 K uniform) with a localised Gaussian heat source switching on at $t = 0$. The evolution shows radial heat diffusion from the source.

<p align="center">
  <img src="results/transient_evolution.png" width="700">
</p>

### Showcase 3 — Spatial Convergence Study

Manufactured-solution verification using $T_{\text{exact}} = \sin(\pi x) \sin(\pi y)$. The observed convergence rate is **2.00**, confirming second-order spatial accuracy.

<p align="center">
  <img src="results/convergence_study.png" width="550">
</p>

| Grid (N×N) | Spacing h | L∞ Error | Observed Order |
|:----------:|:---------:|:--------:|:--------------:|
| 11 × 11   | 1.00e-01  | 8.27e-03 | —              |
| 21 × 21   | 5.00e-02  | 2.06e-03 | 2.01           |
| 41 × 41   | 2.50e-02  | 5.14e-04 | 2.00           |
| 81 × 81   | 1.25e-02  | 1.29e-04 | 2.00           |
| 161 × 161 | 6.25e-03  | 3.21e-05 | 2.00           |

---

## Technical Details

- **Linear system assembly**: COO → CSR sparse matrices (`scipy.sparse`)
- **Direct solver**: SuperLU via `spsolve` (optimal for moderate grid sizes)
- **Obstacle handling**: masked cells with identity rows in system matrix
- **Neumann BCs**: ghost-cell discretisation embedded in matrix assembly

---

## References

1. Crank, J. & Nicolson, P. (1947). *A practical method for numerical evaluation of solutions of partial differential equations of the heat-conduction type*. Mathematical Proceedings of the Cambridge Philosophical Society, 43(1), 50–67.

2. LeVeque, R. J. (2007). *Finite Difference Methods for Ordinary and Partial Differential Equations*. SIAM.

3. Versteeg, H. K. & Malalasekera, W. (2007). *An Introduction to Computational Fluid Dynamics: The Finite Volume Method*. Pearson.

---

## License

MIT — see [LICENSE](LICENSE).

---

<p align="center">
  <strong>DHN — Differential Hub Numerics</strong><br>
  <a href="https://www.dhn-numerics.com">dhn-numerics.com</a> · <a href="mailto:info@dhn-numerics.com">info@dhn-numerics.com</a>
</p>
