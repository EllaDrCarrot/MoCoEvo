# Offline 3D Consumer Packing Terminal

A lightweight, local-only web prototype for running exported frozen MoCoEvo `(G*, S*)` policies on consumer hardware with **zero runtime LLM calls**, **no cloud access**, and an interactive 3D step-by-step packing inspector.

## Features

- **100% Offline Deterministic Execution**: Runs AST-validated frozen Python policies inside an isolated worker process (`worker.py`).
- **Live `(G*, S*)` Decision Inspector**: Displays the current arriving cuboid, step latency breakdown, top-ranked candidate placements, and live policy comparisons.
- **Pre-Exported Policies (`policies/`)**: Includes frozen MoCoEvo champions (`mocoevo_gpt`, `mocoevo_ds_s12`, `mocoevo_ds_s1`) alongside baseline heuristics (`meoh_gpt`, `eoh_deepseek`, `heightmap_contact`, `ems_bestfit`) for immediate side-by-side comparison.
- **Built-in Demo Cases**: Includes 16 four-family benchmark examples (`examples/`) and 5 held-out non-800 hard instances (`unseen_cases/`).

## Quick Launch

From the repository root:

```bash
python consumer_terminal/app.py
```

By default, the local loopback HTTP server binds to `http://127.0.0.1:8765` and opens in your browser. Use `--port 8766` or `--no-browser` if needed.
