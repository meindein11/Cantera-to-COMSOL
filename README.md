# Cantera to COMSOL

A plasma-assisted H2/air combustion coupling between [Cantera](https://cantera.org/) (0D reactor chemistry) and COMSOL Multiphysics (2D Heat Transfer in Solids + Transport of Diluted Species), driven live via the [`mph`](https://github.com/MPh-py/MPh) Python package.

## Cantera side

- **`Plasma-assisted ignition surrogate using OH radical seeding.py`** - core reactor model. `compute_source_terms(T, P, Y, dt, ...)` advances a 0D constant-pressure reactor by one timestep, optionally injecting plasma-produced radicals (OH, O, H, N, ...), and returns updated T, P, Y, net production rates (including per-species `R_H2`/`R_O2`/`R_OH`/`R_H2O` in mol/(m^3*s) for driving COMSOL's Reactions node), and heat release rate. Also includes `estimate_ignition_delay()` and a sub-cycling/convergence-check facility (`n_substeps`, `adaptive_substeps`, `convergence_check()`).
- **`Corrected 1D H2 air FreeFlame comparison.py`** - 1D premixed flame (laminar flame speed, species/temperature profiles), baseline vs. OH-seeded.
- **`h2o2.yaml`** - the H2/O2/N2 mechanism (GRI-Mech 3.0 submechanism) used throughout.

## File-exchange test harness

Validates the COMSOL <-> Cantera batch data-exchange protocol and timing before real COMSOL integration:

- **`write_comsol_state.py`** - writes a fake "COMSOL state" (`comsol_state.json`): a batch of mesh points (x, y, T, P, Y, optional radical_source).
- **`run_cantera_step.py`** - reads that batch, calls `compute_source_terms()` once per point (loading Cantera's mechanism once per batch, not per point), writes `cantera_result.json`.
- **`read_cantera_result.py`** - validates/prints the result batch (keys present, values finite, per-point success/failure summary).
- **`run_roundtrip_test.py`** - runs the above three in a loop over many simulated points/iterations, reports timing, and writes `cantera_result_for_comsol.csv` (the actual file format COMSOL's Interpolation function nodes import).

## Live COMSOL coupling

- **`run_coupled_loop.py`** - uses `mph` to drive a real COMSOL session: extracts T and species concentrations from pre-built "Point Evaluation" nodes at each mesh point, converts concentrations to Cantera mass fractions, runs `compute_source_terms()`, writes the batch CSV, refreshes COMSOL's Interpolation nodes, extends the Time Dependent study, and re-solves - closing the loop. Supports `--dry-run` (everything except the actual solve) and extensive `# TODO: VERIFY` annotations documenting exactly which Comsol/mph API calls were tested live vs. remain unverified against the specific model.

## COMSOL models

- **`plasma_combustion_model.mph`**
- **`plasma_combustion_model_coupled.mph`**

## Requirements

`cantera`, `numpy`, `mph` (plus a local COMSOL installation for `run_coupled_loop.py`).
