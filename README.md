# 2D Navier-Stokes Solver with ML-Accelerated Initialization

A from-scratch 2D incompressible Navier-Stokes solver using the SIMPLE algorithm, with a neural network that learns converged flow states to accelerate convergence by roughly 4x to 13x depending on Reynolds number.

Built entirely in Python with NumPy/SciPy (solver), CuPy (GPU backend), and PyTorch (ML initialization).

![Solver Validation](figures/01_validation.png)

## What this project demonstrates

The solver implements CFD fundamentals directly: a staggered MAC grid, SIMPLE pressure-velocity coupling, and QUICK convection via deferred correction, the same algorithms used inside commercial codes like STAR-CCM+ and ANSYS Fluent, built here from first principles rather than treated as a black box. A CuPy backend adds GPU acceleration with automatic CPU/GPU profiling and hardware selection.

On top of that, a PCA-compressed neural network predicts the full flow state (u, v, p) for a given Reynolds number and warm-starts the solver, cutting iteration count from thousands down to several hundred (5,850 to 634 at Re = 1000, for example). The physics doesn't change: the ML initialization only changes where the solver starts, not where it converges.

## Key results

| Metric | Value |
|--------|-------|
| Benchmark | Lid-driven cavity, Ghia et al. (1982) |
| Re range validated | 100, 400, 1000 |
| ML speedup vs cold start | 4.4x to 13.4x, mean ~10x, across an 8-point Re sweep that overlaps the training data |
| GPU crossover | ~512² cells (GPU is slower than CPU below this) |
| Solver convergence | Normalized mass residual < 5x10⁻⁴ |

### ML-accelerated initialization

The solver's main bottleneck is iteration count. Re = 1000 requires roughly 6,000 SIMPLE iterations from a cold start (u=v=p=0). A small neural network (PCA + MLP, ~4,700 parameters) learns the mapping from Reynolds number to the converged flow state. At inference, the predicted state serves as the initial condition, cutting iterations by roughly an order of magnitude.

![ML Convergence Comparison](figures/07_ml_convergence.png)
![ML Speedup](figures/08_ml_speedup.png)

The eight sweep points overlap the training data, so these speedups are mostly measured where the network has already seen the converged answer. I haven't published results at unseen Reynolds numbers yet, and I'd expect them to be lower. Both initialization paths converge to the same solution within the specified tolerance.

### Solver validation

Centerline velocity profiles validated against Ghia, Ghia & Shin (1982) at Re = 100, 400, and 1000. Grid independence confirmed at Re = 400 across 32², 64², and 128² grids.

![Grid Independence](figures/02_grid_independence.png)

### Flow physics

![Streamlines](figures/04_streamlines.png)
![Pressure Fields](figures/05_pressure.png)

### Performance

GPU dispatch overhead dominates at this problem's scale, so CuPy is actually slower than plain NumPy for most of the grid sizes tested here. The crossover to a GPU advantage sits close to a 512x512 mesh.

![GPU Crossover](figures/06_gpu_crossover.png)

## Architecture

```
solver.py                  - Driver script with Re-based parameter tuning
simple.py                  - SIMPLE algorithm (momentum, pressure correction, QUICK)
grid.py                    - Staggered MAC grid
boundary.py                - Lid-driven cavity boundary conditions
post.py                    - Ghia benchmark data, centerline extraction, plotting

generate_data.py           - Generates training data (solver sweep across Re)
ml_init.py                 - PCA + MLP network, training, inference
benchmark_ml.py            - Cold start vs ML init comparison
validate_ml.py             - Rigorous generalization and solution identity tests
evaluate_model.py          - Model diagnostics (training curves, per-Re error)

generate_final_figures.py  - Reproduces all portfolio figures
```

## Numerical method

**Governing equations**: 2D steady incompressible Navier-Stokes (momentum + continuity).

**Discretization**: Finite volume on a staggered MAC grid. Pressure at cell centers, u-velocity on vertical faces, v-velocity on horizontal faces. This naturally avoids checkerboard pressure oscillations without Rhie-Chow interpolation.

**Convection**: Selectable first-order upwind or QUICK (Quadratic Upstream Interpolation for Convective Kinematics) via deferred correction. The implicit part uses upwind for diagonal dominance; the explicit correction adds third-order accuracy.

**Diffusion**: Second-order central differencing.

**Pressure-velocity coupling**: SIMPLE (Semi-Implicit Method for Pressure-Linked Equations). Momentum equations solved with Jacobi-style point updates, pressure correction via sparse direct solve (SciPy `splu` with cached LU factorization, refactorized every 10 iterations).

**Under-relaxation**: Velocity (α_u) and pressure (α_p) under-relaxation factors tuned per Reynolds number. Higher Re requires more conservative relaxation to maintain stability with Jacobi momentum updates.

## ML initialization method

**Problem**: The SIMPLE algorithm requires thousands of iterations to converge from a zero initial condition because the flow field must develop from nothing.

**Approach**: Train a small network to predict the converged flow state as a function of Reynolds number, and use this prediction as the initial condition instead of zeros.

**Architecture**:
1. **PCA compression**: SVD on the training flow states (concatenated u, v, p vectors of dimension ~49,000) identifies ~6 principal components that capture 99.95% of variance.
2. **MLP**: A 2-hidden-layer network (64 units, GELU activation, ~4,700 parameters) maps normalized Re to PCA coefficients.
3. **Reconstruction**: Predicted coefficients are projected back through the PCA basis to recover the full (u, v, p) state.

**Training**: 79 converged solutions at Re = 25, 50, 75, ..., 2000. PCA computed on training set only (no data leakage). 80/20 train/val split. AdamW optimizer with cosine annealing, early stopping on validation loss.

**Limitation**: The model is trained for a fixed geometry (unit square cavity) with Re as the only variable. Extending to variable geometry would require parameterizing the domain (e.g., CST weights for airfoils) and training on a geometry-diverse dataset, which is an open research problem in its own right.

## Quick start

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

### Run the solver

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

### ML initialization (full pipeline)

```bash
# Step 1: Generate training data (~30-40 min)
python generate_data.py

# Step 2: Train the model (~1-2 min)
python ml_init.py --train --data ./ml_data

# Step 3: Evaluate model health
python evaluate_model.py

# Step 4: Benchmark ML vs cold start
python benchmark_ml.py --Re 750            # single Re
python benchmark_ml.py --sweep             # full sweep

# Step 5: Rigorous validation
python validate_ml.py --skip-extrap

# Reproduce all figures
python generate_final_figures.py
```

## CLI reference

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

## Current limitations and context

While the ML-accelerated initialization demonstrates a real iteration reduction, a few things are worth keeping in mind before reading these results as a production-ready technique.

**Baseline comparison**: The reported speedup is measured against a cold start (initialized with entirely zero fields). In standard CFD practice, a parameter sweep across Reynolds numbers would typically use a continuation method instead, for example using the converged solution from Re = 900 as the initial guess for Re = 1000. Benchmarking the ML initialization against continuation would be a more rigorous test of its practical value, and I haven't run that comparison yet.

**Geometric generalization**: The model is trained for a fixed geometry (the unit square cavity) and acts as an efficient interpolator over the single Reynolds number input. It cannot generalize to new geometries (aspect ratio changes, airfoils, internal pipes) without retraining the PCA basis and MLP from scratch. Moving beyond a fixed domain would mean adopting a geometry-aware architecture such as a graph neural network or a Fourier neural operator, rather than extending this one.

**Steady-state assumption**: The network is trained on steady-state solutions up to Re = 2000. The lid-driven cavity remains technically steady up to roughly Re ≈ 8000, past which secondary instabilities appear. Because this implementation is built entirely on the steady-state SIMPLE algorithm, the ML initialization approach cannot capture transient behavior, vortex shedding, or turbulent transition.

## References

- Ghia, U., Ghia, K. N., & Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method. *Journal of Computational Physics*, 48(3), 387-411.
- Patankar, S. V. (1980). *Numerical Heat Transfer and Fluid Flow*. Hemisphere Publishing.
- Leonard, B. P. (1979). A stable and accurate convective modelling procedure based on quadratic upstream interpolation. *Computer Methods in Applied Mechanics and Engineering*, 19(1), 59-98.

## License

MIT
