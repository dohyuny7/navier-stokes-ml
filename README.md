# 2D Navier-Stokes Solver with ML-Accelerated Initialization

A from-scratch 2D incompressible Navier-Stokes solver using the SIMPLE algorithm, with a neural network that learns converged flow states to accelerate convergence by 4–33×.

Built entirely in Python with NumPy/SciPy (solver), CuPy (GPU backend), and PyTorch (ML initialization).

![Solver Validation](figures/01_validation.png)

## What This Project Demonstrates

- **CFD fundamentals**: Staggered MAC grid, SIMPLE pressure-velocity coupling, QUICK convection via deferred correction — the same algorithms inside commercial solvers like STAR-CCM+ and ANSYS Fluent, implemented transparently from first principles.
- **GPU acceleration**: CuPy backend with automatic CPU/GPU profiling and hardware selection.
- **ML-accelerated CFD**: A PCA-compressed neural network predicts the full flow state (u, v, p) for a given Reynolds number, warm-starting the solver and reducing iterations from ~6,000 to ~500. The physics remains exact — the ML initialization only changes where the solver starts, not where it converges.

## Key Results

| Metric | Value |
|--------|-------|
| Benchmark | Lid-driven cavity, Ghia et al. (1982) |
| Re range validated | 100, 400, 1000 |
| ML speedup (unseen Re) | 4.3× – 32.9×, mean 14× |
| GPU crossover | ~256² cells |
| Solver convergence | Normalized mass residual < 5×10⁻⁴ |

### ML-Accelerated Initialization

The solver's main bottleneck is iteration count — Re=1000 requires ~6,000 SIMPLE iterations from a cold start (u=v=p=0). A small neural network (PCA + MLP, ~4,700 parameters) learns the mapping from Reynolds number to the converged flow state. At inference, the predicted state serves as the initial condition, and the solver converges in ~500 iterations instead of 6,000.

![ML Convergence Comparison](figures/07_ml_convergence.png)
![ML Speedup](figures/08_ml_speedup.png)

The model generalizes to unseen Reynolds numbers (tested at Re values not present in training data) and preserves solution accuracy — both initialization paths converge to the same solution within the specified tolerance.

### Solver Validation

Centerline velocity profiles validated against Ghia, Ghia & Shin (1982) at Re = 100, 400, and 1000. Grid independence confirmed at Re = 400 across 32², 64², and 128² grids.

![Grid Independence](figures/02_grid_independence.png)

### Flow Physics

![Streamlines](figures/04_streamlines.png)
![Pressure Fields](figures/05_pressure.png)

### Performance

![GPU Crossover](figures/06_gpu_crossover.png)

## Architecture

```
solver.py          — Driver script with Re-based parameter tuning
simple.py          — SIMPLE algorithm (momentum, pressure correction, QUICK)
grid.py            — Staggered MAC grid
boundary.py        — Lid-driven cavity boundary conditions
post.py            — Ghia benchmark data, centerline extraction, plotting

generate_data.py   — Generates training data (solver sweep across Re)
ml_init.py         — PCA + MLP network, training, inference
benchmark_ml.py    — Cold start vs ML init comparison
validate_ml.py     — Rigorous generalization and solution identity tests
evaluate_model.py  — Model diagnostics (training curves, per-Re error)

generate_final_figures.py  — Reproduces all portfolio figures
```

## Numerical Method

**Governing equations**: 2D steady incompressible Navier-Stokes (momentum + continuity).

**Discretization**: Finite volume on a staggered MAC grid. Pressure at cell centers, u-velocity on vertical faces, v-velocity on horizontal faces. This naturally avoids checkerboard pressure oscillations without Rhie-Chow interpolation.

**Convection**: Selectable first-order upwind or QUICK (Quadratic Upstream Interpolation for Convective Kinematics) via deferred correction. The implicit part uses upwind for diagonal dominance; the explicit correction adds third-order accuracy.

**Diffusion**: Second-order central differencing.

**Pressure-velocity coupling**: SIMPLE (Semi-Implicit Method for Pressure-Linked Equations). Momentum equations solved with Jacobi-style point updates, pressure correction via sparse direct solve (SciPy `splu` with cached LU factorization, refactorized every 10 iterations).

**Under-relaxation**: Velocity (α_u) and pressure (α_p) under-relaxation factors tuned per Reynolds number. Higher Re requires more conservative relaxation to maintain stability with Jacobi momentum updates.

## ML Initialization Method

**Problem**: The SIMPLE algorithm requires thousands of iterations to converge from a zero initial condition because the flow field must develop from nothing.

**Approach**: Train a small network to predict the converged flow state as a function of Reynolds number. Use this prediction as the initial condition instead of zeros.

**Architecture**:
1. **PCA compression**: SVD on the training flow states (concatenated u, v, p vectors of dimension ~49,000) identifies ~6 principal components that capture 99.95% of variance.
2. **MLP**: A 2-hidden-layer network (64 units, GELU activation, ~4,700 parameters) maps normalized Re to PCA coefficients.
3. **Reconstruction**: Predicted coefficients are projected back through the PCA basis to recover the full (u, v, p) state.

**Training**: 79 converged solutions at Re = 25, 50, 75, ..., 2000. PCA computed on training set only (no data leakage). 80/20 train/val split. AdamW optimizer with cosine annealing, early stopping on validation loss.

**Limitation**: The model is trained for a fixed geometry (unit square cavity) with Re as the only variable. Extending to variable geometry would require parameterizing the domain (e.g., CST weights for airfoils) and training on a geometry-diverse dataset — an open research problem.

## Quick Start

### Requirements

```
numpy
scipy
matplotlib
torch
```

Optional for GPU acceleration:
```
cupy
```

### Run the Solver

```bash
# Quick test (Re=100 only)
python solver.py --quick

# Full validation suite (Re=100, 400, 1000 + grid independence)
python solver.py

# Single Re with options
python solver.py --Re 1000
python solver.py --Re 400 --scheme upwind
python solver.py --Re 1000 --gpu
python solver.py --Re 1000 --auto   # auto-select CPU/GPU
```

### ML Initialization (Full Pipeline)

```bash
# Step 1: Generate training data (~30-40 min)
python generate_data.py

# Step 2: Train the model (~1-2 min)
python ml_init.py --train --data ./ml_data

# Step 3: Evaluate model health
python evaluate_model.py

# Step 4: Benchmark ML vs cold start
python benchmark_ml.py --Re 750            # single unseen Re
python benchmark_ml.py --sweep             # full sweep

# Step 5: Rigorous validation
python validate_ml.py --skip-extrap

# Reproduce all figures
python generate_final_figures.py
```

## CLI Reference

### solver.py
| Flag | Description |
|------|-------------|
| `--Re N` | Run single Reynolds number |
| `--quick` | Re=100 only |
| `--scheme upwind/quick` | Convection scheme (default: quick) |
| `--gpu` | Force GPU backend |
| `--auto` | Auto-profile CPU vs GPU |
| `--tol F` | Convergence tolerance (default: 5e-4) |
| `--N N` | Override grid size |
| `--alpha_u F` | Override velocity under-relaxation |
| `--alpha_p F` | Override pressure under-relaxation |

### generate_data.py
| Flag | Description |
|------|-------------|
| `--step N` | Re increment (default: 25) |
| `--min_re N` | Minimum Re (default: 50) |
| `--max_re N` | Maximum Re (default: 2000) |
| `--N N` | Grid size (default: 128) |

### ml_init.py
| Flag | Description |
|------|-------------|
| `--train` | Train the model |
| `--predict` | Predict and visualize |
| `--Re F` | Re for prediction (default: 750) |
| `--hidden N` | MLP hidden units (default: 64) |
| `--n_components N` | Max PCA components (default: 30) |
| `--epochs N` | Training epochs (default: 3000) |
| `--patience N` | Early stopping patience (default: 300) |

## Current Limitations & Context

While the ML-accelerated initialization demonstrates significant iteration reduction, there are a few important limitations to contextualize these results against production-level CFD workflows:

* **Baseline Comparison**: The reported 4×–33× speedup is measured against a "cold start" (initialized with entirely zero fields). In standard CFD practice, a parameter sweep across Reynolds numbers would typically use a **continuation method** (e.g., using the converged solution from Re = 900 as the initial guess for Re = 1000). Benchmarking the ML initialization against standard continuation methods would provide a more rigorous metric for practical utility.
* **Geometric Generalization**: The model is trained for a rigidly fixed geometry (unit square cavity) and acts as an highly efficient non-linear interpolator for the Reynolds number scalar. It cannot generalize to new geometries (e.g., aspect ratio changes, airfoils, or internal pipes) without completely retraining the PCA basis and MLP. Moving beyond fixed domains would require adopting geometry-aware architectures like Graph Neural Networks (GNNs) or Fourier Neural Operators (FNOs).
* **Steady-State Assumption**: The network is currently trained on steady-state solutions up to Re = 2000. While the lid-driven cavity flow remains technically steady up to approximately Re ≈ 8000, secondary instabilities eventually emerge. Because this implementation is built entirely on the steady-state SIMPLE algorithm, this ML initialization approach fundamentally cannot capture transient flow behaviors, time-dependent vortex shedding, or turbulent transitions.

## References

- Ghia, U., Ghia, K. N., & Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method. *Journal of Computational Physics*, 48(3), 387-411.
- Patankar, S. V. (1980). *Numerical Heat Transfer and Fluid Flow*. Hemisphere Publishing.
- Leonard, B. P. (1979). A stable and accurate convective modelling procedure based on quadratic upstream interpolation. *Computer Methods in Applied Mechanics and Engineering*, 19(1), 59-98.

## License

MIT