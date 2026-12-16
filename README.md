# MoCoEvo: Offline LLM-Guided Modular Heuristic Coevolution for Millisecond-Level Online 3D Packing on Consumer Edge Devices

Official implementation of **MoCoEvo**, a two-stage offline framework that uses a large language model (LLM) to coevolve a coupled **candidate generator (`G`)** and **candidate scorer (`S`)** as compact, deterministic Python programs for local online 3D bin packing (3D-BPP) without runtime LLM calls.

---

## Overview

- **Stage 1 — Feedback-Guided Modular Coevolution (`llm_ahd_3dbpp/`)**: Jointly evolves `(G, S)` via a 2D Mean–CVaR$_{10\%}$ Pareto archive, trace critic audits, $2\times 2$ shared-prefix multi-suffix counterfactual module attribution, smooth-gain Discounted-UCB scheduling, paired F-Race screening, inner CMA-ES weight calibration, and a held-out 144-instance retention gate.
- **Stage 2 — Verified Counterexample Refinement (`instance_side/`)**: Profiles Stage-1 elite weaknesses to synthesize adversarial instances, verifies single-step legal repairs across matched future continuations, and routes targeted refinements back to `G` (candidate coverage) or `S` (ranking).
- **Offline Local Execution (`consumer_terminal/`)**: Exports the selected program pair `(G*, S*)` as frozen Python code executed locally inside an AST-validated worker with **zero runtime LLM calls**.

---

## Repository Structure

```text
MoCoEvo/
├── configs/
│   ├── llm.example.ini              # OpenAI-compatible API template (copy to llm.local.ini)
│   ├── base_disjoint.json           # Shared online 3D-BPP protocol (10x10x10, 100% support)
│   ├── stage1_search.json           # Stage-1 modular coevolution config (96 dev + 144 retention)
│   └── stage2_vcr.example.json      # Stage-2 VCR adversarial synthesis config template
├── llm_ahd_3dbpp/                   # Stage-1 coevolution engine, sandbox, critic, CMA-ES
├── instance_side/                   # Stage-2 VCR fingerprinting, synthesis & repair verification
├── prompts/                         # Jinja2 LLM prompt templates
├── scripts/
│   ├── run_search.py                # Run Stage-1 or Stage-2 modular coevolution
│   ├── run_adversarial.py           # Run Stage-2 VCR adversarial instance generation
│   ├── build_stage2_refinement.py   # Assemble Stage-2 refinement bundle
│   └── evaluate_frozen.py           # Evaluate frozen policies on the 560-instance test split
├── consumer_terminal/               # Standalone offline 3D packing web app & frozen champions
└── data/
    └── splits/disjoint_800/         # Disjoint-800 benchmark (240 dev [96+144] + 560 held-out test)
```

---

## Installation

Requires **Python 3.11+**:

```bash
pip install -r requirements.txt
```

---

## 1. Offline 3D Packing Simulation & Evaluation (Zero LLM Calls)

### Interactive Local 3D Packing Terminal

Run the standalone offline desktop web prototype to inspect step-by-step 3D packing, `(G*, S*)` latency, candidate rankings, and side-by-side policy comparisons in your browser:

```bash
python consumer_terminal/app.py
```

Then open `http://127.0.0.1:8765` in your browser (no internet connection or LLM API key required).

### Evaluate Frozen Policies on Disjoint-800 (560 Held-Out Test Instances)

```bash
# GPT-6.2-Sol seed-2028 frozen champion (Mean U: 0.80460)
python scripts/evaluate_frozen.py \
  --programs-dir consumer_terminal/policies/mocoevo_gpt \
  --manifest data/splits/disjoint_800/validation/manifest.json

# DeepSeek-4.1-flash Stage 1+2 VCR frozen champion (Mean U: 0.76256)
python scripts/evaluate_frozen.py \
  --programs-dir consumer_terminal/policies/mocoevo_ds_s12 \
  --manifest data/splits/disjoint_800/validation/manifest.json
```

---

## 2. LLM-Guided Algorithm Generation (Stage 1 + Stage 2)

First configure your OpenAI-compatible LLM endpoint:

```bash
cp configs/llm.example.ini configs/llm.local.ini
# Edit configs/llm.local.ini with your base_url, model, and api_key
```

### Stage 1: Modular Coevolution Search (100 Iterations)

```bash
python scripts/run_search.py --config configs/stage1_search.json
```

Checkpoints, archive snapshots, and the retention-gated elite are saved under `runs/<timestamp>_search_pareto_coevolution_http_<id>/`.

### Stage 2: Verified Counterexample Refinement (VCR)

1. Point `solvers[0].generator` and `solvers[0].scorer` in `configs/stage2_vcr.example.json` to your Stage-1 elite program files, then generate adversarial counterexample batches:

```bash
python scripts/run_adversarial.py --config configs/stage2_vcr.example.json
```

2. Build the Stage-2 refinement bundle (48 base cases + up to 12 verified counterexamples, shared 144-case retention gate, 30 iterations):

```bash
python scripts/build_stage2_refinement.py \
  --stage1-run runs/<STAGE1_RUN_DIR> \
  --instance-runs runs_stage2/<VCR_BATCH_1> runs_stage2/<VCR_BATCH_2> \
  --output runs_stage2/refinement_bundle \
  --iterations 30 \
  --seed 2026
```

3. Run Stage-2 module-routed refinement:

```bash
python scripts/run_search.py \
  --config runs_stage2/refinement_bundle/S2-M4/search_batch.json \
  --initial-run runs_stage2/refinement_bundle/S2-M4/initial
```

4. Evaluate the final frozen policy on the 560 held-out test instances:

```bash
python scripts/evaluate_frozen.py \
  --run-dir runs/<STAGE2_RUN_DIR> \
  --manifest data/splits/disjoint_800/validation/manifest.json
```

---

## Summary Results on Disjoint-800 (560 Held-Out Test Instances)

Three-seed means (seeds 2026–2028) under the `10×10×10` / `100%` bottom-support / 6-rotation online protocol:

| Method | DeepSeek-4.1-flash (Mean / CVaR$_{10\%}$) | GPT-6.2-Sol (Mean / CVaR$_{10\%}$) | Qwen4-Max (Mean / CVaR$_{10\%}$) |
| :--- | :---: | :---: | :---: |
| Best Classical OR (Heightmap-Contact) | 67.71% / 40.33% | 67.71% / 40.33% | 67.71% / 40.33% |
| Best Single-Module Baseline (EoH / MEoH) | 72.75% / 52.10% | 74.93% / 55.24% | 71.25% / 46.34% |
| Modular Baseline (E2OC) | 68.49% / 44.11% | 71.79% / 50.20% | 69.83% / 44.37% |
| **MoCoEvo Stage 1** | 73.43% / 51.06% | 78.34% / 60.36% | 71.75% / 46.63% |
| **MoCoEvo Stage 1 + 2 (VCR)** | **74.32% / 52.75%** | **78.50% / 60.65%** | **73.81% / 49.82%** |

---

## License

Released under the [MIT License](LICENSE). See [data/README.md](data/README.md) for benchmark dataset sources and attribution.
