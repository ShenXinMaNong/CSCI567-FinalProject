# CSCI 567 final project

Course guide: https://spkreddy.org/csci567project.html . Check it first when a requirement is unclear.

## Task

Pick a paper, find its central claim, examine the evidence, propose an alternative hypothesis that explains the same
results, and run a small experiment where the two explanations predict different outcomes.

## Project

- **Paper:** Zeng et al., AAAI 2023, https://arxiv.org/abs/2205.13504 . Code: https://github.com/cure-lab/LTSF-Linear
  at commit `0c11366`.
- **Alternative Hypothesis:** Transformers fail to benefit from a longer look-back because of hyperparameters tuned
  for L=96 and a small training budget, not because attention loses temporal information.
  
## Repo layout

- `ImplementationCode/`
    - `code/`: `setup.sh` (clones the paper's code, creates `.venv`, applies `patches/`, downloads data), `scripts/`,
      `final_batch/` (plan, runner and launcher of ltsf-final-v1). `LTSF-Linear/`, `.venv/` and `dataset/` are
      git-ignored.
    - `result/`: `report_bundle/` (ltsf-final-v1), `ltsf_lr_extension_v1/`, `ltsf_results_review/`, `figures/`,
      `timing_logs/`, `legacy_runs/`, `dlinear_reproduction/`.
    - `notes/`: Jetstream2 setup, compute estimate.
- `ReportDocument/`: `proposal/`, `checkin/`, `report/` (`final.tex` and the style file only; local only,
  git-ignored), `paper/` (PDF, local only).
- The run records in the result bundles are byte-identical to what ran on the instance. Do not edit them.
- `ltsf_final_batch.py` was edited after the runs (the notes in its report template were removed), so it no longer
  matches the `batch_runner` hash in `frozen_manifest.json`. `lr_extension.py` checks that hash: it needs the original
  file, from git history or from `/workspace/ltsf_final_package.zip` on the instance (`/workspace/final_batch/` now
  holds the edited version).
- Report: `cd ReportDocument/report && tectonic final.tex`. NeurIPS 2026 style, numeric citations. The paper's tables
  and figures are written as "Table 2 of [1]".

## Jetstream2

Guide: https://github.com/Saipraneet/jetstream2-guide/blob/main/README.md#your-first-session-costs-about-2-credits

- **Allocation:** NSF ACCESS `CIS262089` (cloud `CIS262089_IU`)
- **Instance:** `ltsf`, g3.large (a100-20, 20 GB). Everything is on the `/workspace` volume, which survives shelving:
    - `FinalProject/`: target of `js2 push-code`. It mirrors `ImplementationCode/` (`EXP_LOCAL` in `.js2.conf`).
    - `final_batch/`, `lr_extension/`: the runners.
    - `experiments/ltsf-final-v1/` (with `source_snapshot/` and checkpoints), `experiments/ltsf-lr-extension-v1/`.
    - `venv/` (Python 3.12, torch 2.14+cu132), `env.sh`.
- **js2** (`~/bin/js2`, configured by `.js2.conf`):
    - `js2 start ltsf`, `js2 stop ltsf` (shelve), `js2 ssh ltsf '<cmd>'` (stdin is not forwarded).
    - Upload with scp:
      `scp -i ~/.ssh/id_ed25519 -o UserKnownHostsFile=$HOME/.jetstream2/known_hosts <file> ubuntu@149.165.151.16:<path>`
    - `js2 pull-results` only syncs `code/LTSF-Linear/logs/`. For `/workspace/experiments/`, use
      `ssh … 'tar …' | tar -x` and compare hashes.
- **If unshelve fails:** check free slots on
  https://grafana.jetstream-cloud.org/public-dashboards/b39f9f91452949389a4d333c3f451eac . Each vGPU size has its
  own pool. With 0 free a100-20 slots it always fails (`schedule_instances`); with 2 or more it usually works.
  `compute_unshelve_instance` is a host fault: retry.
- **Rules:**
    - Run `start` / `stop` only when the user asks.
    - Before `stop`: check `who`, `tmux ls` and `nvidia-smi`, and pull the results.
    - Before `js2 launch`, a resize or a flavor change: state the flavor and the SU estimate, and get confirmation.
    - The allocation lists every team's instance. Only touch `ltsf`.
