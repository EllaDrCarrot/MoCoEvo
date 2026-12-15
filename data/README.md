# Disjoint-800 Online 3D Bin Packing Benchmark

This directory contains the **Disjoint-800** online 3D-BPP benchmark (`data/splits/disjoint_800/`) used in MoCoEvo.

## Composition and Provenance

Disjoint-800 consists of **800 balanced instances** (**200 per family**) sampled uniformly from four public online 3D-BPP families:

| Family | Count | Source | Description |
| :--- | :---: | :--- | :--- |
| `cut_1` | 200 | Zhao et al. (AAAI 2021) | Guillotine-cut exact-fit instances (type 1) |
| `cut_2` | 200 | Zhao et al. (AAAI 2021) | Guillotine-cut exact-fit instances (type 2) |
| `rs` | 200 | Zhao et al. (AAAI 2021) | Randomly sampled online item streams |
| `pct_discrete` | 200 | Zhao et al. (ICLR 2022) | 150-item integer-dimension streams from `setting123_discrete` (pure geometry) |

## Split Structure

All splits are stratified evenly across the four families:

- `development/train_base_manifest.json` — **96 instances** (24/family) used for MoCoEvo search, trace prompting, and inner CMA-ES (`D_dev`).
- `development/retention_manifest.json` — **144 instances** (36/family) held out during search exclusively for elite retention gating (`D_ret`).
- `development/manifest.json` — Combined **240 development instances** (60/family) used by search baselines.
- `validation/manifest.json` — Strictly held-out **560 test instances** (140/family) used only for final frozen-policy evaluation (`D_val`).

## Packing Protocol

All instances share the identical pure-geometry online protocol:
- Container size: `10 × 10 × 10`
- Orientations: 6 axis-aligned rotations
- Stability: `100%` bottom-area support
- Candidate cap: `256` proposals per step
- No future lookahead, item reordering, or skipping
