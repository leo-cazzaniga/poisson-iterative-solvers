# WI4201 Scientific Computing — Computer Project

**Group 5:** Tima Seleznev, Arno Heens and Leo Cazzaniga  
**MSc Applied Mathematics — TU Delft**

## Overview

Iterative Solvers and Domain Decomposition for the Poisson Equation.

This project investigates the convergence and computational performance of iterative solvers for the two-dimensional Poisson equation, discretized using the standard five-point finite-difference stencil.

The following methods are considered:

- Symmetric Successive OverRelaxation (SSOR)
- Conjugate Gradient (CG)
- SSOR-preconditioned Conjugate Gradient (SSOR-PCG)
- Additive Schwarz-preconditioned Conjugate Gradient (AS-PCG)

## Repository structure

| File | Description |
|---|---|
| `solvers.py` | System assembly, solver implementations, preconditioners and error computation. |
| `experiments.py` | Numerical experiments, CPU time measurements, regression analyses and plotting scripts. |
| `requirements.txt` | Required Python packages. |
| `README.md` | Installation and execution instructions. |

## Installation

Install the required Python packages by running:

```bash
python -m pip install -r requirements.txt
```

The `scikit-sparse` package requires SuiteSparse. If installation through pip fails, a Conda environment can alternatively be created using conda-forge:

```bash
conda create -n wi4201 -c conda-forge python=3.12 numpy scipy matplotlib cycler threadpoolctl "scikit-sparse>=0.5.0"
conda activate wi4201
```

## Running the experiments

To reproduce all included numerical experiments without interactive input, run the following command from the repository directory:

```bash
python -c "import matplotlib; matplotlib.use('Agg'); import experiments"
```

The figures are saved as SVG files in the current directory. Numerical measurements and regression results are printed to the terminal.

To display the figures interactively, run:

```bash
python experiments.py
```

The experiments follow the order of the corresponding sections of the report.

**Note:** The discretization error experiment reaches a mesh resolution of N = 2048 and may require substantial RAM. Measured CPU times may differ from those reported due to differences in hardware, software versions and BLAS threading configurations.
