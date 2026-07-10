# Physics Engine — Computational Physics Library

Physics Engine is a pure-Python computational physics backend written for two audiences simultaneously: the **PhysicsAI autonomous research platform** (where it powers an LLM agent's tool-calling layer) and the **independent developer or physicist** who wants a well-tested numerical library with no hidden framework magic. Every function is implemented from scratch using NumPy and SciPy primitives, governed by the same equations found in graduate physics texts, and validated against analytical solutions wherever a closed form exists. The design philosophy is that numerical accuracy and agent-readability are not in tension — every result bundles its governing equation, relative error, and convergence diagnostics in one uniform return object, making it equally useful for a human reading the output and an LLM deciding what to relay to a user.

**Python 3.12+** | **NumPy** | **SciPy** | **Matplotlib** | **pytest**

---

## Installation

```bash
pip install -r requirements.txt
```

Physics Engine runs fully standalone. The broader PhysicsAI platform (arxiv-agent, PostgreSQL, ChromaDB) is **not required**. The library only needs the packages listed in `requirements.txt`.

---

## Architecture

```
physics_engine/
├── numerical_methods/       # Level 1: ODE solvers, root finding, linear algebra, integration
├── simulations/             # Level 2: Physics simulations with visualisations
├── computational_physics/   # Level 3: PDEs, FEM, MD, Monte Carlo
├── advanced/                # Level 4: Galaxy formation, fluids, FDTD, quantum circuits
├── _types.py                # PhysicsResult — uniform return type for all functions
├── _registry.py             # TOOL_REGISTRY — agent-facing manifest
└── _plotting.py             # Plot / animation / CSV utilities
```

The four levels form a deliberate dependency hierarchy: Level 1 has no physics assumptions; Level 2 uses Level 1 solvers for specific physics problems; Levels 3 and 4 compose all lower levels for more expensive computations.

### The `PhysicsResult` contract

Every public function in this library returns a `PhysicsResult` dataclass. This uniform contract is what makes the library usable as an LLM tool backend — the agent always knows where to find the answer, the error, and a path to any generated figure.

| Field | Type | Purpose |
|-------|------|---------|
| `equation_latex` | `str` | Governing equation in LaTeX — the law the computation implements |
| `numerical_result` | `Any` | Primary answer (scalar, array, or dict depending on function) |
| `error_vs_analytical` | `float \| None` | Relative error `\|num − exact\| / \|exact\|` (where analytical solution exists) |
| `convergence` | `ConvergenceInfo \| None` | Iterations, final residual, convergence flag for iterative methods |
| `assumptions` | `list[str]` | Simplifying assumptions made (e.g., "no air resistance", "small angle") |
| `accuracy_statement` | `str` | Human-readable accuracy summary, auto-generated |
| `plot_path` | `str \| None` | Path to saved Matplotlib figure (PNG) |
| `animation_path` | `str \| None` | Path to saved GIF animation |
| `csv_path` | `str \| None` | Path to raw data CSV |

The `accuracy_statement` is always machine-populated via `build_accuracy_statement()`. When an exact solution is available the library computes it, stores the relative error in `error_vs_analytical`, and writes a statement such as:

```
Validated against analytical solution — relative error = 3.45e-08.
```

---

## TOOL_REGISTRY

The 56 public functions are registered at import time in `TOOL_REGISTRY`, a plain dictionary keyed by `snake_case` function name. Each entry carries the parameter schema, governing equation, category, and a live callable — everything an LLM tool-calling layer needs to route natural-language requests to the right computation.

```python
from physics_engine import TOOL_REGISTRY, registry_manifest

# List all available tools
for tool in registry_manifest():
    print(f"{tool['name']}: {tool['description']}")
```

`registry_manifest()` returns a JSON-serialisable list (callables stripped out) suitable for direct injection into an OpenAI-style `tools` parameter or Anthropic's `tools` block.

---

## Level 1 — Numerical Methods

The foundation layer. No physics-domain knowledge is baked in — these are general-purpose solvers that happen to be validated on physics problems.

### ODE Solvers

Six time-stepping schemes of increasing accuracy, all accepting the same `f(t, y)` interface:

| Method | Order | Function | Validated On |
|--------|-------|----------|--------------|
| Forward Euler | O(h) | `euler_method` | SHM, radioactive decay |
| Heun (Improved Euler) | O(h²) | `heun_method` | SHM |
| Explicit Midpoint | O(h²) | `midpoint_method` | SHM |
| Ralston RK2 | O(h²) | `rk2_method` | SHM |
| Classic Runge-Kutta | O(h⁴) | `rk4_method` | SHM, nonlinear pendulum |
| Dormand-Prince | adaptive | `rk45_adaptive` | SHM |

Higher-level **physics wrappers** accept physical parameters (frequency, initial conditions) instead of raw ODE functions, compute the analytical solution, measure the relative error, and save a labelled figure:

- `solve_shm` — Simple harmonic oscillator: x'' + ω²x = 0; exact solution x(t) = A cos(ωt + φ)
- `solve_pendulum` — Nonlinear pendulum: θ'' + (g/L) sin θ = 0; compares numerical to linearised analytical
- `solve_radioactive_decay` — N'(t) = −λN; exact solution N(t) = N₀ e^(−λt)
- `solve_logistic` — P'(t) = rP(1 − P/K); exact solution P(t) = K / (1 + Ce^(−rt))

```python
from physics_engine.numerical_methods.odes import solve_shm

result = solve_shm(omega=2.0, x0=1.0, t_max=10.0, method="rk4", dt=0.01)
print(result.equation_latex)
# "x'' + \omega^2 x = 0"
print(result.accuracy_statement)
# "Validated against analytical solution — relative error = 3.45e-08."
print(result.plot_path)
# "physics_engine/outputs/odes/shm_rk4.png"
```

### Root Finding

Four bracketing and open methods, with Illinois acceleration on the false-position variant to avoid slow convergence near repeated roots:

| Method | Convergence | Function |
|--------|-------------|----------|
| Bisection | Linear, guaranteed | `bisection` |
| Newton-Raphson | Quadratic (near root) | `newton_raphson` |
| Secant | Superlinear (~1.618) | `secant_method` |
| False Position (Illinois) | Superlinear, bracket-safe | `false_position` |

Physics applications:

- `find_kepler_eccentric_anomaly` — Solves Kepler's transcendental equation M = E − e sin E for eccentric anomaly E given mean anomaly M and eccentricity e
- `find_quantum_well_energy` — Finds bound-state energy levels of a 1D finite square well by solving the transcendental matching conditions at the well boundaries
- `find_transcendental_root` — Dispatcher for standard transcendental equations (x = cos x, tan x = x, etc.)

Every root-finder populates `convergence` (iterations, residual history) so the caller can inspect how quickly the method closed in on the answer.

### Linear Algebra

Six decomposition and eigenvalue methods, all implemented without calling `numpy.linalg.solve` internally — they exist precisely to show the algorithm, not to wrap a LAPACK call:

- `gaussian_elimination` — Augmented-matrix row reduction with partial pivoting; solves Ax = b
- `lu_decomposition` — Doolittle LU with partial pivoting; efficient for multiple right-hand sides
- `cholesky_decomposition` — Cholesky factorisation L Lᵀ = A for symmetric positive-definite A; O(n³/3) flops
- `qr_decomposition` — Modified Gram-Schmidt QR; stable for ill-conditioned matrices
- `jacobi_eigenvalue` — Off-diagonal annihilation for symmetric matrices; returns all eigenvalues and eigenvectors
- `power_iteration` — Finds the dominant eigenvalue/eigenvector pair; useful for large sparse problems
- `solve_coupled_oscillators` — Assembles the mass-stiffness system for N coupled oscillators, diagonalises, and returns normal-mode frequencies and mode shapes

All methods record their result against `numpy.linalg` as the ground truth, so `error_vs_analytical` reflects residual from the LAPACK reference solution.

### Numerical Integration

Four quadrature strategies ranging from the simple to the stochastic:

- `trapezoidal_rule` — Composite trapezoidal; error O(h²); exact for linear functions
- `simpsons_rule` — Composite Simpson 1/3; error O(h⁴); exact for polynomials up to degree 3
- `gaussian_quadrature` — Gauss-Legendre n-point rule; exact for polynomials up to degree 2n−1
- `monte_carlo_integration` — Uniform sampling on [a, b]; error O(1/√N); useful for high-dimensional problems

Physics applications:

- `integrate_gaussian_probability` — Computes P(a ≤ X ≤ b) for X ~ N(μ, σ²); compared to `scipy.special.erf`
- `compute_partition_function` — Canonical Z = Σ exp(−Eₙ / kT) over a discrete energy spectrum
- `estimate_pi_monte_carlo` — Classic circle-in-square estimator; illustrates O(1/√N) convergence

---

## Level 2 — Physics Simulations

Higher-level simulations that compose Level 1 solvers with physics-domain knowledge. All produce plots or animations by default; pass `save_plot=False` to suppress.

### Mechanics

- **Projectile motion** (`simulate_projectile`) — 2D trajectory under gravity with optional quadratic drag (F_drag = ½ ρ C_d A v²) and wind vector; compares range and apex to vacuum analytical formula
- **Double pendulum** (`simulate_double_pendulum`) — Full Euler-Lagrange equations of motion for two-link pendulum; tracks total mechanical energy to detect numerical drift; produces animated GIF of the chaotic trajectory

### N-Body Gravity

- **N-body gravity** (`simulate_nbody`) — Direct O(N²) Velocity Verlet integration of gravitational N-body problem; supports Barnes-Hut O(N log N) tree for large N; conserves momentum by construction; outputs energy and momentum drift diagnostics

### Orbital Mechanics

- **Planetary orbits** (`simulate_planetary_orbits`) — RK4 integration of Newtonian two-body problem; validates Kepler's third law (T² ∝ a³) against preset configurations; computes escape velocity and orbital eccentricity
- **Lagrange points** (`find_lagrange_points`) — Solves the effective potential of the circular restricted three-body problem to locate all five L1–L5 equilibrium points; plots the Jacobi constant contours

### Waves and PDEs (Level 2)

- **Wave equation** (`solve_wave_equation_fd`) — FTCS finite difference discretisation of u_tt = c² u_xx with configurable boundary conditions; stability checked against CFL criterion (c Δt/Δx ≤ 1); animated
- **Heat equation** (`solve_heat_equation_fd`) — FTCS and Crank-Nicolson schemes for u_t = α u_xx; CN is unconditionally stable; compared to analytical Fourier-series solution
- **Poisson equation** (`solve_poisson_1d`) — Direct tridiagonal solve of −u'' = f(x) via Thomas algorithm; validated against exact solution for polynomial source terms

### Quantum Mechanics (Level 2)

- **Infinite square well** (`solve_infinite_square_well`) — Analytical eigenstates ψₙ(x) = √(2/L) sin(nπx/L) with energy Eₙ = n²π²ħ²/(2mL²); normalisation integral checked to ≤ 10⁻¹⁰
- **Quantum harmonic oscillator** (`solve_quantum_harmonic_oscillator`) — Hermite polynomial eigenfunctions via recurrence; energies Eₙ = (n + ½)ħω; plots probability densities for n = 0 … N
- **Quantum tunnelling** (`solve_quantum_tunneling`) — Transfer-matrix method for rectangular barrier; computes transmission coefficient T(E) = |t|² across an energy sweep; compared to WKB approximation
- **Wave packet** (`simulate_wavepacket`) — Split-operator (spectral) propagation of a Gaussian wave packet; absorbing boundary layers suppress reflections; animated in real and momentum space

### Statistical Mechanics

- **Ising model** (`simulate_ising_model`) — 2D square-lattice Metropolis Monte Carlo; detects ferromagnetic phase transition via peak in susceptibility χ = (⟨M²⟩ − ⟨M⟩²) / kT; returns magnetisation and energy per spin vs temperature
- **Random walk** (`simulate_random_walk`) — Ensemble of 1D/2D random walkers; fits mean squared displacement ⟨r²⟩ = 2dDt to recover diffusion constant D; validates Einstein diffusion law
- **Brownian motion** (`simulate_brownian_motion`) — Langevin dynamics with viscous drag and random force; recovers Einstein relation D = kT/γ from long-time MSD

---

## Level 3 — Computational Physics

More computationally expensive methods that sit above Level 2 in abstraction and cost.

### General PDE Interface

- **`solve_pde`** — Unified entry point for heat, wave, and Poisson equations; dispatches to the appropriate Level 2 solver based on a `problem_type` parameter; designed for agent calls that do not specify a numerical scheme

### Finite Element Method

- **`solve_fem_1d`** — Linear 1D FEM for second-order BVPs −(p u')' + q u = f on [a, b]; assembles global stiffness matrix via 2-point Gauss quadrature on each element; applies Dirichlet BCs by row elimination; error measured against manufactured solution

### Molecular Dynamics

- **`simulate_md`** — 2D Lennard-Jones molecular dynamics with Velocity Verlet time integration; computes the pair potential V(r) = 4ε[(σ/r)¹² − (σ/r)⁶]; periodic boundary conditions; reports temperature, pressure, and radial distribution function; energy drift used as accuracy diagnostic

### Monte Carlo

- **`metropolis_ising_1d`** — Metropolis algorithm for the 1D Ising chain; exact solution available (Onsager-like); reports relative error in free energy vs analytical value
- **`monte_carlo_integral`** — Importance-sampled Monte Carlo integration; compares variance reduction from importance sampling against naive uniform sampling

---

## Level 4 — Advanced

Production-grade implementations of research-level algorithms. These functions are the most expensive and produce the most detailed outputs.

### Gravitational Dynamics

- **`simulate_gravitational_orbits`** — Multi-planet RK4 integrator with adaptive timestep control; handles highly eccentric orbits via step-size reduction near periapsis; computes orbital elements (a, e, i) from the state vector at each output step

### Galaxy Formation

- **`simulate_galaxy`** — Barnes-Hut O(N log N) N-body simulation with a Hernquist density profile for the initial conditions; tracks virial ratio 2T/|W| as a measure of dynamical equilibrium; produces particle-plot animation of disk formation

### Fluid Simulation

- **`simulate_fluid`** — Stam (1999) stable-fluids Navier-Stokes solver on a 2D grid; advects velocity and density fields via semi-Lagrangian back-tracing; pressure projection via FFT enforces incompressibility; supports smoke-plume, vortex-ring, and buoyancy-driven presets

### FDTD Electromagnetics

- **`simulate_fdtd_2d`** — 2D TM-mode finite-difference time-domain solver for Maxwell's equations on a staggered Yee grid; Mur first-order absorbing boundary conditions; sources: point dipole, plane wave, Gaussian pulse; outputs E_z and H fields as animated GIF

### Quantum Circuit Simulator

- **`create_circuit`** — Returns a `QuantumCircuit` object backed by a statevector of dimension 2ⁿ (n ≤ 10 qubits); supports H, X, Y, Z, CNOT, Toffoli, RX/RY/RZ, and user-defined unitary gates; `simulate()` runs the full statevector evolution and returns measurement probabilities

```python
from physics_engine.advanced.quantum_computing import create_circuit

qc = create_circuit(n_qubits=2)
result = qc.h(0).cnot(0, 1).simulate("bell_state")
print(result.equation_latex)
# "|Phi^+> = (|00> + |11>) / sqrt(2)"
print(result.numerical_result)
# {'00': 502, '11': 498}  — equal Bell state superposition
print(result.accuracy_statement)
# "Converged in 1 iterations; final residual = 2.00e-03."
```

---

## Agent Integration

The `TOOL_REGISTRY` is designed to be injected directly into any LLM tool-calling layer. Each entry is a self-describing schema:

```python
from physics_engine import TOOL_REGISTRY

# Build an OpenAI-style tool list
tools = [
    {
        "name": name,
        "description": entry["description"],
        "parameters": entry["parameters"],
    }
    for name, entry in TOOL_REGISTRY.items()
]
# Pass `tools` to your LLM API call
```

Every `PhysicsResult` is designed for the agent to relay verbatim to the user. The fields map directly onto the components of a well-structured scientific answer:

```python
result = TOOL_REGISTRY["solve_shm"]["callable"](omega=2.0, x0=1.0)

agent_response = f"""
Solved: {result.equation_latex}

{result.accuracy_statement}

Assumptions: {', '.join(result.assumptions)}
Plot saved to: {result.plot_path}
"""
```

The agent need not understand physics — it only needs to know that `equation_latex` is the governing law, `accuracy_statement` is the one-line quality summary, and `plot_path` points to a figure it can surface to the user. The library handles all numerical details internally.

The `"equation"` field in each `TOOL_REGISTRY` entry is also present, letting the agent tell the user *which physical law* is being applied before the computation runs — a key feature for educational and research assistant use-cases.

---

## Testing

```bash
pytest physics_engine/tests/ -q
```

The suite currently contains **511 tests** across all four levels. Test files mirror the package structure exactly:

```
tests/
├── test_numerical_methods/
│   ├── test_odes.py
│   ├── test_root_finding.py
│   ├── test_linear_algebra.py
│   └── test_integration.py
├── test_simulations/
│   ├── test_mechanics.py
│   ├── test_nbody.py
│   ├── test_quantum.py
│   ├── test_statistical.py
│   └── test_waves_pde.py
├── test_computational_physics/
│   ├── test_pde.py
│   ├── test_fem.py
│   ├── test_md.py
│   └── test_monte_carlo.py
└── test_advanced/
    ├── test_gravity.py
    ├── test_galaxy.py
    ├── test_fluids.py
    ├── test_electromagnetics.py
    └── test_quantum_computing.py
```

Every method that has a known analytical solution is tested against it with an explicit tolerance threshold in the assertion. For example, the RK4 SHM solver is required to achieve a relative error below 10⁻⁶ at the standard test parameters. Iterative methods are tested for convergence within a fixed iteration budget. Decomposition methods are validated by checking that the reconstructed matrix matches the original to within machine epsilon.

The library uses an `InMemorySessionFactory` pattern for database-free test environments so the test suite runs offline with no external services.

---

## Outputs

All visualisations are written to `physics_engine/outputs/` organised by category:

```
outputs/
├── odes/          # ODE solver phase portraits and time series
├── root_finding/  # Convergence plots, bracket histories
├── integration/   # Error-vs-N convergence curves
├── mechanics/     # Trajectory plots, energy conservation
├── nbody/         # Particle animations
├── orbital/       # Orbit plots, Lagrange point maps
├── pde/           # Space-time heatmaps, wave animations
├── quantum/       # Wavefunction plots, tunnelling curves
├── statistical/   # Phase diagrams, MSD fits
├── computational/ # FEM mesh, MD radial distribution functions
└── advanced/      # Galaxy animations, FDTD field snapshots
```

Every function writes three file types when visualisation is enabled:

| Extension | Content | Field |
|-----------|---------|-------|
| `.png` | Matplotlib figure | `result.plot_path` |
| `.gif` | Multi-frame animation | `result.animation_path` |
| `.csv` | Raw numerical arrays | `result.csv_path` |

Pass `save_plot=False` to any function to suppress file output and return only the numerical result. This is the recommended mode for batch computations and unit tests.

---

## Design Principles

**From scratch, not from wrappers.** The goal is not to call `scipy.integrate.solve_ivp` and relabel the output. The Euler method implements the Euler method — the code is the algorithm, readable as pseudocode. SciPy is used only as a validation oracle (ground truth for error measurement) and for a small number of special functions (e.g., Hermite polynomials in the QHO solver).

**Analytical validation is mandatory.** Any function for which a closed-form solution exists must compute that solution and store the relative error in `error_vs_analytical`. If there is no analytical solution (e.g., the double pendulum) the accuracy diagnostic falls back to a physical conservation law (energy drift, momentum drift) or a convergence residual.

**Agent-first return types.** The `PhysicsResult` dataclass has a `to_dict()` method with a custom NumPy JSON encoder. Any result can be serialised to JSON and embedded in an LLM conversation turn without preprocessing.

**Uniform interface.** Every public function accepts plain Python scalars and lists; NumPy arrays are accepted but not required. The `PhysicsResult` fields are always the same regardless of which function produced it, so agent code that processes results does not need to branch on function type.
