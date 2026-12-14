# Interpreting the completed LTSF study

Source: the uploaded `report_bundle.zip`, received December 3, 2026. All figures below are test-set metrics unless stated otherwise. This memo analyzes completed runs; it does not propose additional training or select a winning protocol after inspecting test performance.

## Main finding

The tested optimization interventions did **not consistently recover an advantage from longer Transformer input histories**. Learning-rate selection improved average Transformer forecasting accuracy, but increasing input length from 96 to 336 still increased mean MSE in every reported Transformer condition on both datasets. The paper-era DLinear control improved with longer history and remained substantially more accurate in these settings.

This weakens the specific alternative that these defaults alone explain the missing long-history benefit. It does not establish that attention intrinsically loses temporal information, rule out other optimization choices, or refute every broader version of the alternative hypothesis.

## Verification performed

- 96 unique configurations completed: 78 new jobs plus 18 imported ETTh1 baseline/search jobs; zero recorded failures.
- Every archived training log was matched to its result record: final MSE/MAE, minimum validation loss and selected epoch.
- All 78 new jobs recorded successful exit codes. Their streamed final-test sample/element counts match the corresponding dataset counts and channel dimensions.
- Both fixed-budget Transformer conditions completed all 20 epochs. Logs confirm that the delayed schedule actually held the initial LR through the first 15 training epochs and then reduced it by a factor of ten.
- Learning-rate choices were independently recalculated from validation scores for all candidates and all three seeds. Selected metrics were not chosen by test MSE.
- The 20 reported mean/SD groups, 30 paired length differences and six paired interactions were independently recomputed.
- 662 consistency checks passed. This verifies the supplied logs and aggregation, not an independent reimplementation of all models or a full audit of preprocessing code.
- Recorded wall time for the 78 new subprocesses totals **15.65 hours**. It excludes the earlier 18 jobs and any server idle time.

Historical source/data hashes and the exact metric implementation are not independently verifiable for the 18 imported jobs. Keep this provenance limitation in the report. New-job hashes and environment information are in the bundle. The new-run environment was Python 3.12.3, PyTorch 2.14.0+cu132, NumPy 2.3.5, GRID A100X-20C with 20 GiB VRAM.

## Experimental comparison

Both datasets use horizon 720, input lengths 96/336, batch size 32 and seeds 2021/2022/2023. Default = LR 0.0001, at most 10 epochs, patience 3, type1 decay. Tuned uses validation-selected LR with the same training protocol. Extended fixes 20 epochs with patience 20 and retains type1. Delayed uses the same 20-epoch allowance but holds LR until the end of epoch 15 before a tenfold reduction. Extended and Delayed freeze the LR selected under the baseline protocol rather than retuning it under each intervention.

Transformer selected LR: 0.00003 for both ETTh1 lengths; 0.0003 for both Electricity lengths. DLinear selected LR: ETTh1 96=0.005 and 336=0.01; Electricity 96=0.001 and 336=0.01.

### ETTh1: test MSE, mean +/- sample SD over three seeds

| Condition | Input 96 | Input 336 | Change in mean MSE with longer input |
|---|---:|---:|---:|
| Default Transformer | 1.116648 +/- 0.108440 | 1.138097 +/- 0.081363 | +1.92% |
| Tuned Transformer | 1.053608 +/- 0.039477 | 1.109332 +/- 0.084080 | +5.29% |
| Extended Transformer | 1.053610 +/- 0.039478 | 1.107203 +/- 0.087707 | +5.09% |
| Delayed Transformer | 1.081325 +/- 0.062547 | 1.097561 +/- 0.102283 | +1.50% |
| DLinear | 0.541008 +/- 0.024689 | 0.486284 +/- 0.010886 | -10.12% |

### Electricity: test MSE, mean +/- sample SD over three seeds

| Condition | Input 96 | Input 336 | Change in mean MSE with longer input |
|---|---:|---:|---:|
| Default Transformer | 0.301244 +/- 0.029022 | 0.301886 +/- 0.017083 | +0.21% |
| Tuned Transformer | 0.283107 +/- 0.004982 | 0.290303 +/- 0.013280 | +2.54% |
| Extended Transformer | 0.283107 +/- 0.004982 | 0.290303 +/- 0.013280 | +2.54% |
| Delayed Transformer | 0.282755 +/- 0.004794 | 0.290988 +/- 0.012427 | +2.91% |
| DLinear | 0.242612 +/- 0.000094 | 0.203640 +/- 0.000103 | -16.06% |

Positive percentage means longer input was worse. SD is seed-to-seed sample SD, not a confidence interval or standard error. These are descriptive comparisons; do not infer significance from the percentage or overlapping error bars alone.

## What changed, and what did not

### Learning-rate selection helps overall accuracy

Relative to Default, Tuned lowers mean MSE by 5.65% (L=96) and 2.53% (L=336) on ETTh1, and by 6.02% and 3.84% on Electricity. Therefore, the defensible finding is not that optimization never matters. It matters for forecasting accuracy, but the observed improvement does not translate into a consistent relative advantage for longer input.

### Longer training often selects the same early model

Electricity's Tuned and Extended test values are identical for every seed and length. This is consistent with validation selecting the same early checkpoint, not a missing training run: all Extended jobs completed 20 epochs. Selected epochs were 3/1/2 for L=96 and 2/1/8 for L=336 in both conditions.

On ETTh1, Extended keeps the same best epochs as Tuned in five of six seed/length combinations. One long-input run moves from epoch 6 to epoch 14, giving a small aggregate change. Thus, extending the available training time usually did not produce a model preferred by the validation procedure.

Delayed decay does change training and some selected epochs, but does not consistently reverse the relative long-input penalty. Report these interventions as finite tests of training choices, not proof that the model was globally optimized.

### DLinear's benefit is not only due to choosing different LRs at the two lengths

The primary report selects each length's LR by validation. As a diagnostic using the already completed grid, holding DLinear's LR fixed also yields lower mean MSE at L=336 for **all three candidates on both datasets**. The reductions are 6.49%-10.88% on ETTh1 and 16.04%-16.15% on Electricity. This diagnostic does not add experiments or select a new primary configuration by test score. It shows that the descriptive DLinear length benefit is not explained solely by its length-specific LR selection.

## Uncertainty and the hypothesis

Primary paired quantity: Delta = MSE(L=336) - MSE(L=96). Intervention effect = Delta_after - Delta_before. A negative intervention effect is a more favorable relative effect of longer input.

| Dataset | Contrast | Mean interaction | Descriptive paired t 95% interval |
|---|---|---:|---:|
| ETTh1 | Tuned - Default | +0.034275 | [-0.311989, +0.380538] |
| ETTh1 | Extended - Tuned | -0.002131 | [-0.011277, +0.007015] |
| ETTh1 | Delayed - Extended | -0.037357 | [-0.228135, +0.153422] |
| Electricity | Tuned - Default | +0.006554 | [-0.110939, +0.124048] |
| Electricity | Extended - Tuned | 0 | Degenerate zero: same selected epochs and test metrics |
| Electricity | Delayed - Extended | +0.001037 | [-0.001516, +0.003590] |

All nondegenerate intervals include zero. The zero-width Electricity Extended interval is not evidence of population equivalence; it arises because the three measured differences are exactly zero. These intervals have only two degrees of freedom and are descriptive, with no multiple-comparison correction. Do not claim a statistically established architectural mechanism or universal negative effect of long input.

Seed-level outcomes are mixed even when means favor shorter input. For example, ETTh1 Delayed has a long-input MSE gain in two seeds and a loss in one; its average still favors shorter input. Do not hide those seeds, select the favorable seeds, or switch from mean performance to majority voting after inspecting results.

## Recommended wording for the report

“Across ETTh1 and Electricity at a 720-step forecasting horizon, validation-based learning-rate selection improved Transformer accuracy but did not consistently recover gains from extending the input history from 96 to 336 steps. Increasing the training allowance to 20 epochs and delaying learning-rate decay likewise failed to establish a reliable relative long-history benefit. DLinear benefited from longer histories on both datasets and retained a substantial accuracy advantage in the tested settings. These results do not support the tested tuning/training-budget explanation for the missing long-history gains, but they neither exclude other optimization protocols nor establish the paper's proposed temporal-information-loss mechanism.”

This wording separates an observed empirical pattern from a mechanism that our experiment does not measure directly. Avoid “we proved Transformers cannot use temporal order,” “the paper is completely correct,” or “we disproved all undertraining explanations.”

## How to fit the four-page report

1. **Paper and central claim:** distinguish ranking (“linear models outperform the compared forecasters”) from explanation (“temporal information loss”). Link to optimization, linear models, generalization and attention in the course.
2. **Evidence and weak points:** use your own reading of Table 2, Fig. 4/appendix Fig. 6 and Table 5. A released-script bug is a reproducibility concern, not proof that the published curve used that bug. Do not present claims from your preliminary notes as newly verified facts.
3. **Alternative hypothesis:** state the finite, testable tuning/training explanation. It was plausible before these results, and a negative outcome remains informative.
4. **Design:** compress the fixed 96-run matrix and prediction table. Explain validation-only LR/checkpoint selection, the three seeds, scope reduction and patience change.
5. **Results:** use one compact two-dataset figure and a table of paired length changes; include variability. Put the full 20-row MSE/MAE table and every LR candidate in the appendix.
6. **Discussion:** state the bounded negative finding and what remains uncertain. Distinguish temporal-order information from prediction accuracy.

Appendix: full hyperparameters, all seed results, validation selections, runtime/environment and hashes, failed cloud-start attempts (not failed model runs), code link, AI assistance and the group's actual contributions. Do not invent who did what. Three seeds, only one Transformer family, two datasets, two input lengths, one horizon, a small LR grid and inherited validation-loader behavior constrain the conclusion. The extension followed observation of earlier ETTh1 results, so it is exploratory rather than preregistered. DLinear and Transformer have matching candidate counts but not equal wall-clock budgets or independently optimized schedules.

The existing comparison PNG/PDF files were visually inspected and are readable. Their error bars show SD. Numerical audit details are retained in audit_summary.json and audit_checks.txt. No original result file was modified, and no new model training is needed merely to write this report.
