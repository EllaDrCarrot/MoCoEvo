# MoCoEvo: LLM-Guided Modular Heuristic Coevolution for Local Online 3D Packing Assistance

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

### 1. Zero-API-Key Frozen Policy Reproduction

Evaluate the exported frozen MoCoEvo champions directly on the held-out 560-instance `Disjoint-800` validation set with **zero LLM calls**:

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

### 2. Zero-API-Key End-to-End Smoke Test

Verify the full Stage-1 search loop (AST validation, critic, counterfactual replay, F-Race, inner CMA-ES, retention gate) offline using the built-in `--provider fake` mock backend:

```bash
python scripts/run_search.py --config configs/stage1_smoke.json --provider fake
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

1. Update `target` and `solvers[0]` in `configs/stage2_vcr.example.json` to point to your Stage-1 elite `generator.py` and `scorer.py`, then synthesize and verify adversarial counterexamples (typically 2 batches with different seeds):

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

All MoCoEvo numbers report matched three-seed means (seeds 2026–2028) under the strict `10×10×10` / `100%` bottom-support / 6-rotation online protocol:

| Method | DeepSeek-4.1-flash (Mean / CVaR$_{10\%}$) | GPT-6.2-Sol (Mean / CVaR$_{10\%}$) | Qwen4-Max (Mean / CVaR$_{10\%}$) |
| :--- | :---: | :---: | :---: |
| Best Classical OR (Heightmap-Contact) | 67.71% / 40.33% | 67.71% / 40.33% | 67.71% / 40.33% |
| Best Single-Module Baseline (EoH / MEoH) | 72.75% / 52.10% | 74.93% / 55.24% | 71.25% / 46.34% |
| Modular Baseline (E2OC) | 68.49% / 44.11% | 71.79% / 50.20% | 69.83% / 44.37% |
| **MoCoEvo Stage 1** | 73.44% / 51.06% | 78.34% / 60.36% | 71.75% / 46.63% |
| **MoCoEvo Stage 1 + 2 (VCR)** | **74.32% / 52.75%** | **78.50% / 60.65%** | **73.81% / 49.82%** |

---

## License

Released under the [MIT License](LICENSE).
