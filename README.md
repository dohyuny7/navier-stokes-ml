# 2D Navier-Stokes Solver with ML-Accelerated Initialization

A from-scratch 2D incompressible Navier-Stokes solver using the SIMPLE algorithm, validated against Ghia et al. (1982), with a small neural network that predicts the converged flow and gives the solver a better starting point. At Reynolds numbers the network has not seen, the solver needs 2.9x to 11.1x fewer iterations than from a cold start, and 1.7x to 3.8x fewer than from a nearby solution.

Built in Python with NumPy/SciPy (solver), CuPy (GPU backend), and PyTorch (ML initialization).

![Solver Validation](figures/01_validation.png)

## What this project demonstrates

The solver implements CFD fundamentals directly: a staggered MAC grid, SIMPLE pressure-velocity coupling, and QUICK convection via deferred correction, built from first principles rather than treated as a black box. A CuPy backend runs the same algorithm on the GPU.

On top of that, a PCA-compressed neural network predicts the full flow state (u, v, p) for a given Reynolds number and warm-starts the solver. The network only changes where the solver starts, not the equations it solves or the tolerance it stops at.

## Key results

| Metric | Value |
|--------|-------|
| Benchmark | Lid-driven cavity, Ghia et al. (1982), Re = 100, 400, 1000 |
| Largest centerline velocity difference from Ghia | 0.011 U_lid (one outlying table entry excluded, see below) |
| Iterations saved vs cold start | 2.9x to 11.1x, mean 6.8x, over 8 unseen Re |
| Iterations saved vs continuation from 0.9 Re | 1.7x to 3.8x, mean 2.6x, same 8 Re |
| GPU vs CPU solution | Same velocity field to within 2 x 10⁻⁶ (relative L2) at Re = 100, 400, 1000 |
| GPU speed | Slower than the CPU on the validation grids (64², 128²); lower time per iteration above roughly 440² |
| Convergence | Normalized mass and momentum residuals < 10⁻⁵ |

### Solver validation

| Case | min u | Ghia | max v | Ghia | min v | Ghia |
|---|---|---|---|---|---|---|
| Re = 100, 64² | -0.2131 | -0.2109 | 0.1787 | 0.1753 | -0.2528 | -0.2453 |
| Re = 400, 64² | -0.3229 | -0.3273 | 0.2980 | 0.3020 | -0.4457 | -0.4499 |
| Re = 1000, 128² | -0.3843 | -0.3829 | 0.3728 | 0.3710 | -0.5214 | -0.5155 |

Values are centerline extrema in units of U_lid. Ghia's are the largest and smallest tabulated points, so they can fall slightly short of the true peak.

At Re = 400, Ghia's tabulated v at x = 0.9063 (-0.238) does not fit the points on either side of it, and this solver gives about -0.39 there. It is plotted as tabulated, marked with a cross, and left out of the comparison above.

The grid study at Re = 400 shows the solution settling as the grid is refined: max v is 0.280, 0.298 and 0.302 on 32², 64² and 128² grids.

![Grid study](figures/02_grid_independence.png)

### ML-accelerated initialization

Each case below is solved to the same tolerance from four starting points. None of these Reynolds numbers are in the training or validation data.

| Re | Cold start | Continuation from 0.9 Re | ML prediction | Interpolated training data |
|---|---|---|---|---|
| 112 | 11,951 | 6,915 | 4,060 | 1,886 |
| 337 | 8,624 | 4,313 | 1,854 | 842 |
| 488 | 7,496 | 3,664 | 1,037 | 406 |
| 637 | 7,356 | 3,293 | 1,301 | 142 |
| 813 | 7,732 | 2,963 | 775 | 10 |
| 1137 | 8,675 | 2,576 | 784 | 10 |
| 1463 | 9,633 | 2,700 | 1,329 | 10 |
| 1687 | 10,268 | 3,103 | 1,723 | 10 |

![Iterations by starting point](figures/08_ml_speedup.png)
![Convergence histories](figures/07_ml_convergence.png)

The network beats both a cold start and continuation. The continuation column does not count the iterations spent on the neighboring solution. The last column uses no network at all: it interpolates linearly between the two nearest training solutions, and it does better still. Counts of 10 mean the starting point already met the tolerance, since 10 is the solver's minimum. See [Limitations](#limitations).

The final velocity fields from the cold and ML starts agree to within 0.13% (relative L2), which is inside the error the tolerance leaves.

### Flow physics

![Streamlines](figures/04_streamlines.png)
![Pressure Fields](figures/05_pressure.png)

The lid corners are singular, so the pressure scale is clipped to show the core of the cavity.

### CPU and GPU

![CPU and GPU](figures/06_gpu_crossover.png)

Measured on a Core i7-14700F and an RTX 5070 Ti. GPU time is nearly constant at about 120 to 130 ms which points to dispatch overhead rather than arithmetic, so the CPU is faster up to 384² and the GPU is about 1.4x faster per iteration at 512². The right panel shows that the two are not doing equal work: see [Limitations](#limitations).

Solved to convergence, the GPU backend reproduces the CPU results, but on these small grids it is far slower:

| Case | CPU iterations | GPU iterations | CPU time | GPU time | Velocity difference (relative L2) |
|---|---|---|---|---|---|
| Re = 100, 64² | 3,146 | 3,146 | 2.6 s | 382 s | 5 x 10⁻⁹ |
| Re = 400, 64² | 2,412 | 2,411 | 2.0 s | 314 s | 1 x 10⁻⁶ |
| Re = 1000, 128² | 8,267 | 8,266 | 28 s | 1,043 s | 2 x 10⁻⁷ |

Each case was run once on a desktop with other programs open, so the times are approximate.

## Architecture

```
solver.py                  - Driver script for the validation cases
simple.py                  - SIMPLE algorithm (momentum, pressure correction, QUICK)
grid.py                    - Staggered MAC grid
boundary.py                - Lid-driven cavity boundary conditions
cases.py                   - Case setup, tolerance and relaxation shared by every script
post.py                    - Ghia benchmark data, centerline extraction, plotting

generate_data.py           - Training data (solver sweep across Re)
ml_init.py                 - PCA + MLP network, training, inference
benchmark_ml.py            - Cold start vs continuation vs ML start at unseen Re
benchmark_gpu.py           - CPU vs GPU time per iteration

generate_final_figures.py  - All figures in this README
figures/data/              - Saved benchmark results behind figures 6-8
tests/                     - QUICK, mass conservation, and comparison with Ghia
```

## Numerical method

**Governing equations**: 2D steady incompressible Navier-Stokes (momentum + continuity).

**Discretization**: Finite volume on a staggered MAC grid. Pressure at cell centers, u-velocity on vertical faces, v-velocity on horizontal faces. This avoids checkerboard pressure oscillations without Rhie-Chow interpolation.

**Convection**: First-order upwind or QUICK (Quadratic Upstream Interpolation for Convective Kinematics) via deferred correction, on every interior face of both momentum equations. The implicit part uses upwind for diagonal dominance; the explicit part adds the difference between the QUICK and upwind fluxes. Next to a wall, where the far-upstream node would be outside the domain, the face value falls back to central differencing.

**Diffusion**: Second-order central differencing.

**Pressure-velocity coupling**: SIMPLE (Semi-Implicit Method for Pressure-Linked Equations). Momentum is advanced with one Jacobi-style sweep per iteration. The pressure correction uses a sparse direct solve on the CPU (SciPy `splu`, refactorized every 50 iterations) and Jacobi-preconditioned conjugate gradients on the GPU.

**Convergence**: The solver stops when the largest of the normalized mass and momentum residuals falls below 10⁻⁵. At 128², that leaves the velocity field within 0.2% (relative L2) of one converged to 10⁻⁷, checked at Re = 100, 400, 1000 and 2000.

**Under-relaxation**: α_u = 0.9 and α_p = 0.3 for every case.

## ML initialization method

**Approach**: Train a small network to predict the converged flow state as a function of Reynolds number, and use the prediction as the initial condition instead of zeros.

**Architecture**:
1. **PCA compression**: SVD on the training states (concatenated u, v, p, 49,408 values at 128²) keeps the 7 components that hold 99.999% of the variance.
2. **MLP**: Two hidden layers (64 units, GELU, 4,743 trainable parameters) map normalized Re to the PCA coefficients.
3. **Reconstruction**: The coefficients are projected back through the PCA basis to the full (u, v, p) state.

**Training**: 79 solutions at Re = 50, 75, 100, ..., 2000, each converged to a residual of 10⁻⁶. Every fifth case is held out for validation (63 training, 16 validation), and the PCA basis and all normalization use the training cases only. AdamW with cosine annealing, keeping the weights with the lowest validation loss.

![Training](figures/09_ml_training.png)

Training and validation errors are similar, so the network is not memorizing its training cases. The predicted velocity field is within about 0.2% (relative L2) of the converged one over most of the range, and up to about 1% below Re ≈ 250, where the flow changes fastest with Re.

## Quick start

```bash
pip install -r requirements.txt
```

For the GPU backend, also install the CuPy build that matches your CUDA version, for example `cupy-cuda13x`.

### Run the solver

```bash
python solver.py --quick              # Re=100 only
python solver.py                      # Re=100, 400, 1000 and the grid study
python solver.py --Re 1000
python solver.py --Re 400 --scheme upwind
python solver.py --Re 1000 --gpu
python solver.py --Re 1000 --auto     # time both backends, use the faster

python -m pytest tests                # about 10 seconds
```

### ML initialization (full pipeline)

```bash
python generate_data.py               # 79 cases, about 35 min on 4 cores
python ml_init.py                     # train, under a minute
python benchmark_ml.py                # about 8 min on 4 cores
python benchmark_gpu.py               # optional, needs CuPy
python generate_final_figures.py
```

Each script lists its options with `--help`.

## Limitations

**The network is not the best use of its own training data**: Linear interpolation between the two nearest training solutions needs fewer iterations than the network at every Re tested. With a single input and samples every 25 in Re, there is little left for a network to learn. A learned map would have to earn its place with more input parameters or much sparser data, which this project does not test.

**Upfront cost**: The iteration counts leave out the 79 solves that produce the training data, so the ML start only pays off when many further Re are needed.

**Basic momentum solver**: One Jacobi sweep per iteration is simple and vectorizes well, but it is why a 128² case takes thousands of iterations. A stronger momentum solver would shrink the cold-start counts, and probably the savings measured against them.

**GPU pressure solve**: The conjugate gradient solve is capped at 100 iterations, so on fine grids each GPU iteration corrects less of the mass imbalance than a CPU iteration (figure above, right). This did not change the iteration count on the 64² and 128² cases above. I have not solved a finer grid to convergence on the GPU, so the lower time per iteration above roughly 440² is not evidence of a faster solve.

**Steady state only**: The cavity flow is steady up to roughly Re ≈ 8000. The solver is a steady-state SIMPLE algorithm and the network is trained on steady solutions up to Re = 2000, so neither captures transient flow, vortex shedding or turbulence. The solver has not been checked above Re = 2000.

**Fixed geometry**: The network interpolates over one input, the Reynolds number, for the unit square cavity. A new geometry needs new training data, a new PCA basis and retraining.

## References

- Ghia, U., Ghia, K. N., & Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method. *Journal of Computational Physics*, 48(3), 387-411.
- Patankar, S. V. (1980). *Numerical Heat Transfer and Fluid Flow*. Hemisphere Publishing.
- Leonard, B. P. (1979). A stable and accurate convective modelling procedure based on quadratic upstream interpolation. *Computer Methods in Applied Mechanics and Engineering*, 19(1), 59-98.

## License

[MIT](LICENSE)
