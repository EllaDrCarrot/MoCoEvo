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

## Source files and conversion

| Family | Source file | Project |
| --- | --- | --- |
| RS | `rs.pt` | [Online 3D Bin Packing with Constrained Deep Reinforcement Learning](https://github.com/alexfrom0815/Online-3D-BPP-DRL/tree/main/dataset) |
| Cut-1 | `cut_1.pt` | [Online-3D-BPP-DRL](https://github.com/alexfrom0815/Online-3D-BPP-DRL/tree/main/dataset) |
| Cut-2 | `cut_2.pt` | [Online-3D-BPP-DRL](https://github.com/alexfrom0815/Online-3D-BPP-DRL/tree/main/dataset) |
| PCT-Discrete | `setting123_discrete.pt` | [Learning Efficient Online 3D Bin Packing on Packing Configuration Trees](https://github.com/alexfrom0815/Online-3D-BPP-PCT) |

The conversion keeps three integer dimensions per item. It drops the terminal full-bin sentinel in Cut-2 and excludes the density field from PCT-Discrete. Each instance ID ends with its zero-based source sequence index. The reported results use MoCoEvo's placement and support rules.

[partition.json](splits/disjoint_800/partition.json) records the sampling seed and partition sizes. The `sources` and `exclude_fingerprint_sources` fields identify inputs used during preparation, including an earlier split excluded by fingerprint. These are provenance identifiers relative to the original data root. The upstream preparation files are not needed at runtime.

## Attribution and use

Please cite the corresponding upstream papers when using these data. The repository's MIT license covers the MoCoEvo code. Consult the upstream projects for their terms covering the datasets and any redistribution.

## Source archive checksums

SHA-256 digests of the original local downloads, before conversion:

```text
896b99c9ad90a37a7ac1ce13116639e9c5e1d08f4dd084da54b59de35c3cae75  cut_1.pt
e86d999c72c7e6d763c61fa7643f524220f944bf7cc43c7818ac129cc6a8ea97  cut_2.pt
57a7ed5695e819c3b09b98a53d4a1368e60f726b69802c4a5315f4d8ecf94cd2  rs.pt
dfc28608ceedfae7b39034efdcb40fe7e2ac5e5722346b216d59f66f3115a5b0  setting123_discrete.pt
```
