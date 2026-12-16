# MoCoEvo: LLM-Guided Modular Heuristic Coevolution for On-Device Online 3D Packing Assistance

Official implementation of **MoCoEvo**, a two-stage offline framework that uses a large language model (LLM) to coevolve a coupled **candidate generator (`G`)** and **candidate scorer (`S`)** as compact, deterministic Python programs for local online 3D bin packing (3D-BPP) without runtime LLM calls.

---

## Overview

Online 3D bin packing assistants on consumer terminals must choose a feasible position and orientation for each arriving item in milliseconds without knowing future arrivals. Existing LLM-based automated heuristic design (AHD) pipelines typically fix candidate construction and evolve only a scoring function—preventing search from recovering placements that were never proposed.

**MoCoEvo** solves this via two offline stages:

1. **Stage 1 — Feedback-Guided Modular Coevolution (`llm_ahd_3dbpp/`)**
   - **2D Mean–CVaR$_{10\%}$ Pareto Archive**: Balances average volume utilization against worst-10% tail reliability, paired with a disjoint 144-instance retention gate (`D_ret`).
   - **Counterfactual Module Attribution**: Combines a linear `TD(λ)` afterstate critic and candidate-slot audits with $2 \times 2$ shared-prefix, multi-suffix (`K=5`) module substitutions to estimate generator/scorer effects $(\bar{E}_G, \bar{E}_S)$ and interaction $\bar{I}_{GS}$.
   - **Adaptive Scheduling & Bilevel Coadaptation**: Allocates single-module revisions via smooth-gain Discounted-UCB with paired F-Race early screening, AST/behavioral deduplication, and paced orthogonal inner CMA-ES weight calibration (zero extra LLM tokens).
2. **Stage 2 — Verified Counterexample Refinement (`instance_side/`)**
   - **Behavior-Guided Adversarial Synthesis**: Profiles Stage-1 elite regrets against reference policies to synthesize diverse adversarial instance constructors.
   - **Multi-Suffix Repair Verification & Module Routing**: Verifies whether a legal single-step alternative improves continuation outcomes across `K=5` matched suffixes and localizes whether the failure stems from missing candidate coverage (`G`) or misranking (`S`), feeding verified witnesses back into the coevolution loop.
3. **Zero-LLM Local Execution (`consumer_terminal/`)**
   - Exports the selected program pair `(G*, S*)` as frozen Python code executed deterministically inside an AST-validated local worker (`4.61–6.07 ms` warm median step latency, `<= 63.76 MiB` observed working set).

---

## Repository Structure

```text
MoCoEvo/
├── configs/
│   ├── llm.example.ini              # OpenAI-compatible API template (copy to llm.local.ini)
│   ├── base_disjoint.json           # Shared online 3D-BPP protocol (10x10x10, 100% support)
│   ├── stage1_search.json           # Full Stage-1 coevolution config (96 dev + 144 retention)
│   ├── stage1_smoke.json            # Minimal 2-iteration smoke test config
│   └── stage2_vcr.example.json      # Stage-2 VCR adversarial synthesis config template
├── llm_ahd_3dbpp/                   # Stage-1 modular coevolution engine, sandbox, critic, CMA-ES
├── instance_side/                   # Stage-2 VCR fingerprinting, synthesis & multi-suffix verification
├── prompts/                         # Jinja2 LLM prompt templates for G/S revision & peer review
├── scripts/
│   ├── run_search.py                # Run Stage-1 or Stage-2 modular coevolution search
│   ├── run_adversarial.py           # Run Stage-2 VCR adversarial counterexample generation
│   ├── build_stage2_refinement.py   # Assemble Stage-2 refinement arms (48 base + 12 VCR cases)
│   └── evaluate_frozen.py           # Zero-LLM offline evaluation on Disjoint-800 validation set
├── consumer_terminal/               # Standalone offline 3D packing web prototype & frozen champions
└── data/
    └── splits/disjoint_800/         # Disjoint-800 benchmark (240 dev [96+144] + 560 held-out test)
```

---

## Installation

MoCoEvo requires **Python 3.11+** and only two lightweight dependencies (`numpy` and `jinja2`):

```bash
pip install -r requirements.txt
```

*(Optional)* Configure your OpenAI-compatible LLM endpoint for real search runs:

```bash
cp configs/llm.example.ini configs/llm.local.ini
# Edit configs/llm.local.ini with your base_url, model, and api_key
```

---

## Quickstart

Run the commands from the repository root. See the [benchmark guide](data/README.md) for dataset sources, fixed splits, and checksums.

### 1. Zero-API-Key Frozen Policy Reproduction

These two examples reproduce individual seed-2028 policies (Table IV). Reproducing the three-seed aggregates in Table I requires additional runs or frozen policies.

Both commands use the same 560 held-out cases with **zero LLM calls**. The evaluator prints the run directory and saves per-case results in `summary.json`.

| Frozen policy | Seed | Expected Mean U | Expected CVaR (10%) |
| --- | ---: | ---: | ---: |
| `mocoevo_gpt` | 2028 | 0.80460 | 0.59964 |
| `mocoevo_ds_s12` | 2028 | 0.76256 | 0.54016 |

The repository contains these two final MoCoEvo policies and a DeepSeek Stage-1 policy. It does not include every search checkpoint, Qwen policy, or the device measurements needed to reproduce all tables.

```bash
# GPT-6.2-Sol seed-2028 frozen champion (expected Mean U: 0.80460)
python scripts/evaluate_frozen.py \
  --programs-dir consumer_terminal/policies/mocoevo_gpt \
  --manifest data/splits/disjoint_800/validation/manifest.json

# DeepSeek-4.1-flash Stage 1+2 VCR frozen champion (expected Mean U: 0.76256)
python scripts/evaluate_frozen.py \
  --programs-dir consumer_terminal/policies/mocoevo_ds_s12 \
  --manifest data/splits/disjoint_800/validation/manifest.json
```

### 2. Zero-API-Key Stage-1 Smoke Test

Exercise two Stage-1 iterations offline using the built-in `--provider fake` mock backend:

```bash
python scripts/run_search.py --config configs/stage1_smoke.json --provider fake
```

Run the offline Stage-2 bundle tests with synthetic archive entries:

```bash
python -m unittest discover -s tests -v
```

### 3. Launch the Offline 3D Consumer Terminal Prototype

Inspect step-by-step 3D packing decisions, candidate scores, and side-by-side policy comparisons locally in your browser:

```bash
python consumer_terminal/app.py
```

Open `http://127.0.0.1:8765` in a browser. No internet connection or LLM API key is required.

---

## Running the Full MoCoEvo Pipeline (HTTP LLM)

After configuring `configs/llm.local.ini`:

### Stage 1: Feedback-Guided Modular Coevolution (100 iterations)

```bash
python scripts/run_search.py --config configs/stage1_search.json --provider http
```

This writes checkpoints, archive snapshots, and the retention-gated elite under `runs/<timestamp>_search_pareto_coevolution_http_<id>/`.

### Stage 2: Verified Counterexample Refinement (VCR)

1. Set `solvers[0].generator` and `solvers[0].scorer` in `configs/stage2_vcr.example.json` to the elite program files from the Stage-1 run you plan to refine. Paths are relative to the configuration file. Keep `target` equal to `solvers[0].name`. To generate two batches, run this command twice with different top-level `seed` values. Record each output directory.

```bash
python scripts/run_adversarial.py --config configs/stage2_vcr.example.json --provider http
```

2. Build the Stage-2 refinement configuration (`48` stratified base cases + up to `12` multi-suffix-verified counterexamples, shared `144`-case retention gate, `30` iterations):

```bash
python scripts/build_stage2_refinement.py \
  --stage1-run runs/<STAGE1_RUN_DIR> \
  --instance-runs runs_stage2/<VCR_BATCH_1> runs_stage2/<VCR_BATCH_2> \
  --output runs_stage2/refinement_bundle \
  --iterations 30 \
  --seed 2026
```

The builder starts all three arms from the Stage-1 elite alone by default. To include additional program pairs, pass their exact node names with `--archive-nodes`. Missing nodes raise an error. Identical program pairs are copied once. The output `a5_ablation_manifest.json` records the actual initialization order, search seed, selected examples, and verification reports. To reproduce an earlier multi-node initialization, specify those nodes explicitly.

Only accepted counterexamples with a successful `multi_suffix_verify` report (`valid` and `robust_blunder` both true) and at least two valid paired continuations qualify. Regenerate or reverify older batches that lack these records. The builder uses the same number of extra examples in each arm and stops if no examples qualify. The `--seed` option controls refinement search. The shared base and stratified control use fixed sampling seeds 2026 and 2027.

3. Run Stage-2 module-routed refinement (`S2-M4` arm):

```bash
python scripts/run_search.py \
  --config runs_stage2/refinement_bundle/S2-M4/search_batch.json \
  --initial-run runs_stage2/refinement_bundle/S2-M4/initial \
  --provider http
```

4. Freeze and evaluate the final elite on the 560 held-out test instances:

```bash
python scripts/evaluate_frozen.py \
  --run-dir runs/<STAGE2_RUN_DIR> \
  --manifest data/splits/disjoint_800/validation/manifest.json
```

---

## Summary Results on Disjoint-800 (560 Held-Out Test Instances)

The two MoCoEvo rows below report matched three-seed means (seeds 2026–2028) under the strict `10×10×10` / `100%` bottom-support / 6-rotation online protocol:

| Method | DeepSeek-4.1-flash (Mean / CVaR$_{10\%}$) | GPT-6.2-Sol (Mean / CVaR$_{10\%}$) | Qwen4-Max (Mean / CVaR$_{10\%}$) |
| :--- | :---: | :---: | :---: |
| Best Classical OR (Heightmap-Contact) | 67.71% / 40.33% | 67.71% / 40.33% | 67.71% / 40.33% |
| Best Single-Module Baseline (EoH / MEoH) | 72.75% / 52.10% | 74.93% / 55.24% | 71.25% / 46.34% |
| Modular Baseline (E2OC) | 68.49% / 44.11% | 71.79% / 50.20% | 69.83% / 44.37% |
| **MoCoEvo Stage 1** | 73.43% / 51.06% | 78.34% / 60.36% | 71.75% / 46.63% |
| **MoCoEvo Stage 1 + 2 (VCR)** | **74.32% / 52.75%** | **78.50% / 60.65%** | **73.81% / 49.82%** |

---

## License

The MoCoEvo code is released under the [MIT License](LICENSE). See [data sources and attribution](data/README.md) for the benchmark.
