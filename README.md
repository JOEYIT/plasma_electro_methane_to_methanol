# Plasma Inverse Design

Inverse design of plasma-activated alloy catalysts (Ag-Pd, Ag-Pt) via genetic algorithm + Bayesian optimization, targeting methanol synthesis from CO2.

## Core Scripts

| File | Description |
|------|-------------|
| `function.py` | Shared utilities: structure generation, MLFF evaluation |
| `genetic_algorithm.py` | GA main loop: population init, crossover, mutation, selection |
| `escape_minimal.py` | Escape operator to avoid local optima in composition space |
| `phasediagram.py` | Pourbaix / phase diagram construction and visualization |
| `gene.py` | Validation: compare GA candidates against DFT references |
| `coupling/optimize.py` | Coupled slab relaxation for selected candidates |

## Notebooks

- `initialization.ipynb` — initial candidate pool construction
- `gaussian_process/` — Gaussian process surrogate model experiments

## Usage

```bash
# Run genetic algorithm (AgPt system; modify element params for AgPd)
python genetic_algorithm.py

# Validate top candidates
python gene.py

# Phase diagram analysis
python phasediagram.py
```
