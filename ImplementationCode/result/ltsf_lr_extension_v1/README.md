# LR grid extension (ltsf-lr-extension-v1)

Follow-up to `ltsf-final-v1`. In that study the validation-selected Transformer LR sat at the edge of the
grid {3e-5, 1e-4, 3e-4}: 3e-5 (lowest) for ETTh1 and 3e-4 (highest) for Electricity. This run adds one LR
beyond each edge to check whether the length-effect result depends on that boundary.

## What ran

- Same instance (GRID A100X-20C), same frozen source snapshot and datasets as `ltsf-final-v1`. Before
  launch, `ImplementationCode/code/scripts/lr_extension.py` checks every file hash against
  `report_bundle/frozen_manifest.json`.
- Baseline protocol is unchanged: Transformer, T=720, L in {96, 336}, seeds 2021-2023, 10 epochs,
  patience 3, type1 schedule.
  - ETTh1 at LR 1e-5: 6 runs.
  - Electricity at LR 1e-3: 6 runs.
- Same selection rule as before: the lowest mean best-validation loss over the 3 seeds, now over the
  4-LR grid.
- Where the selection changed, the delayed arm was rerun at the new LR: 20 epochs, patience 20,
  schedule '4'. That is 6 runs.
- Total: 18 runs, 0 failed, 2026-12-12 02:20-06:20 UTC.

## Files

| Path | Content |
|---|---|
| `console.log` | START/END/SELECT lines from the run |
| `ltsf-lr-extension-v1/summary.json` | selections (mean best val per LR, old vs new grid) and per-run metrics |
| `ltsf-lr-extension-v1/runs/<key>/result.json` | per-run config, metrics, validation history, full args |
| `ltsf-lr-extension-v1/runs/<key>/attempt-001/train.log` | raw training log |
| `report/extension_runs.csv` | the 18 runs, same columns as `report_bundle/all_runs.csv` |
| `report/lr_selection_extended_grid.csv` | mean/SD best validation loss for all 4 LRs |
| `report/updated_selected_seed_results.csv` | `report_bundle/selected_seed_results.csv` with Electricity tuned/delayed replaced by LR 1e-3 runs; `source` column marks the origin |
| `report/updated_report_table.csv` | mean/SD per condition, same layout as `report_table.csv` plus `source` |
| `report/updated_paired_length_differences.csv` | per-seed L336 - L96, for both `original` and `updated` |
| `report/length_effect_summary.csv` | mean diff, SD, mean % change, seeds where L336 is better |
| `report/updated_paired_interactions.csv` | tuned - default and delayed - tuned contrasts of the length effect |

Model checkpoints (`*.pth`, 65 MB each) were not copied. They remain on the instance volume under
`/workspace/experiments/ltsf-lr-extension-v1`.

To regenerate `report/`, run `python3 ImplementationCode/code/scripts/lr_extension_report.py` from the
repository root. It needs only the
standard library. The `original` rows reproduce `report_bundle/paired_length_differences.csv`
exactly.

## Results

Mean best validation loss over 3 seeds. `*` marks the selected LR:

| Dataset, L | 1e-5 | 3e-5 | 1e-4 | 3e-4 | 1e-3 |
|---|---|---|---|---|---|
| ETTh1, 96 | 1.5907 | 1.4178* | 1.4456 | 1.4327 | - |
| ETTh1, 336 | 1.6002 | 1.4503* | 1.4652 | 1.4855 | - |
| Electricity, 96 | - | 0.2607 | 0.2362 | 0.2285 | 0.2207* |
| Electricity, 336 | - | 0.2586 | 0.2440 | 0.2318 | 0.2234* |

- ETTh1: 1e-5 is clearly worse, so 3e-5 is now an interior optimum. The ETTh1 results do not change.
- Electricity: the selection moves from 3e-4 to 1e-3 at both lengths.

Electricity test MSE (mean ± SD, 3 seeds):

| Condition | L | LR 3e-4 (original) | LR 1e-3 (updated) |
|---|---|---|---|
| tuned | 96 | 0.2831 ± 0.0050 | 0.2956 ± 0.0115 |
| tuned | 336 | 0.2903 ± 0.0133 | 0.3009 ± 0.0116 |
| delayed | 96 | 0.2828 ± 0.0048 | 0.2987 ± 0.0093 |
| delayed | 336 | 0.2910 ± 0.0124 | 0.2996 ± 0.0104 |

Electricity length effect, L336 vs L96. Mean of per-seed % change in test MSE; negative means the longer
look-back helps:

| Condition | Original (3e-4) | Updated (1e-3) |
|---|---|---|
| tuned | +2.5%, L336 better in 0/3 seeds | +1.8%, 0/3 |
| delayed | +2.9%, 0/3 | +0.3%, 2/3 (per-seed MSE diff -0.0041, +0.0111, -0.0043) |
| DLinear, for reference | -16.1%, 3/3 | unchanged |

## Observations and caveats

- On Electricity, LR 1e-3 lowers validation loss but raises mean test MSE by 0.009-0.016 in every
  condition × L cell. In 7 of the 12 runs at 1e-3, the best epoch is 1.
- In 3 runs the delayed arm at 1e-3 is identical to tuned: L336 S2021, L336 S2022 and L96 S2022.
  In all three the best epoch is 1, and the two schedules use the same LR for epochs 1-2.
- The extended arm was not rerun at 1e-3, so its rows still use 3e-4 (`source` = "original (selected LR
  not rerun)"). In `ltsf-final-v1`, the Electricity extended arm was identical to tuned in all 6
  seed × L pairs, because type1 halves the LR every epoch.
- 1e-3 is again the top of the extended Electricity grid. A larger LR was not tested.
