# Notices

This repository is a Windows / single-GPU derivation of an existing research
pipeline. It is **not** a clean-room reimplementation of the upstream code, and
it reuses upstream task definitions, data, environment code and product catalog.
Read this file before redistributing, relicensing or using the project
commercially.

## Upstream projects

### shopping-grpo-longhorizon

- Source: <https://github.com/YYHDBL/shopping-grpo-longhorizon>
- Used for: task definitions, SFT and GRPO datasets, Final-200 protocol and
  experiment design.
- Licence: **none declared** at the time of writing (checked 2026-12). All
  rights remain with the original authors. The absence of a licence means the
  default copyright rules apply; do not assume it is open source.

### ShopSimulator

- Source: <https://github.com/ShopAgent-Team/ShopSimulator>
- Used for: ShopSimulator Environment v2.1, Reward v3, Observation v2 and
  Tool schema v2, vendored under `environments/ShopSimulator/`.
- Licence: **none declared** at the time of writing (checked 2026-12). All
  rights remain with the original authors.

### Product catalog

- File: `environments/ShopSimulator/shop_env/data/fine_items_eval_train_all.json.gz`
- The compressed catalog ships with this repository because the environment
  needs it to run. It is derived from the upstream data and remains subject to
  the upstream terms. It is not covered by the MIT licence below.

### Qwen3 models

- Source: <https://huggingface.co/Qwen/Qwen3-0.6B> and
  <https://huggingface.co/Qwen/Qwen3-1.7B>
- Licence: Apache-2.0 (as declared by the Qwen team).
- Model weights, tokenizers and adapters are **not** included in this
  repository.

## What is original here

The following are original glue code by the repository author and are released
under the MIT licence in [`LICENSE`](LICENSE):

- the TRL-based single-GPU training entry points and adapters
  (`src/shopping_grpo/`, `run.py`);
- the in-process environment client and projection layer;
- the evaluation, analysis and figure-generation scripts (`docs/`);
- the written analysis in `README.md` / `README.en.md`.

## Data and result artefacts

- `data/sft/*.jsonl` and `data/grpo/*.jsonl` are derived from upstream teacher
  trajectories. They are included to make the reported run reproducible.
- `docs/results/final200-summary.json`, `docs/trajectories/*.json` and
  `docs/images/*.png` are outputs of this reproduction. They may be reused with
  attribution to this repository and to the upstream projects above.

## No warranty

The software and data are provided "as is", without warranty of any kind. The
author is not responsible for any use that violates upstream terms or applicable
law.
