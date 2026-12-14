# LTSF study: COMPLETE

Completed: 96/96. Failed: 0.

MSE/MAE use held-out test data; lower is better. SD is sample SD across seeds, not standard error.
Learning rates are selected only by mean best validation loss. All conditions are reported; no protocol is selected by test performance.

| Dataset | Condition | Input | LR | Test MSE mean +/- SD | Test MAE mean +/- SD |
|---|---|---:|---:|---:|---:|
| ETTh1 | DLinear | 96 | 0.005 | 0.541008 +/- 0.024689 | 0.527178 +/- 0.017162 |
| ETTh1 | DLinear | 336 | 0.01 | 0.486284 +/- 0.010886 | 0.499262 +/- 0.008092 |
| ETTh1 | default | 96 | 0.0001 | 1.116648 +/- 0.108440 | 0.828692 +/- 0.032110 |
| ETTh1 | default | 336 | 0.0001 | 1.138097 +/- 0.081363 | 0.873727 +/- 0.051782 |
| ETTh1 | delayed | 96 | 3e-05 | 1.081325 +/- 0.062547 | 0.830631 +/- 0.015524 |
| ETTh1 | delayed | 336 | 3e-05 | 1.097561 +/- 0.102283 | 0.861468 +/- 0.057627 |
| ETTh1 | extended | 96 | 3e-05 | 1.053610 +/- 0.039478 | 0.827735 +/- 0.023778 |
| ETTh1 | extended | 336 | 3e-05 | 1.107203 +/- 0.087707 | 0.865234 +/- 0.052665 |
| ETTh1 | tuned | 96 | 3e-05 | 1.053608 +/- 0.039477 | 0.827735 +/- 0.023777 |
| ETTh1 | tuned | 336 | 3e-05 | 1.109332 +/- 0.084080 | 0.866181 +/- 0.051073 |
| electricity | DLinear | 96 | 0.001 | 0.242612 +/- 0.000094 | 0.329252 +/- 0.000836 |
| electricity | DLinear | 336 | 0.01 | 0.203640 +/- 0.000103 | 0.300653 +/- 0.000219 |
| electricity | default | 96 | 0.0001 | 0.301244 +/- 0.029022 | 0.385976 +/- 0.022440 |
| electricity | default | 336 | 0.0001 | 0.301886 +/- 0.017083 | 0.385687 +/- 0.012136 |
| electricity | delayed | 96 | 0.0003 | 0.282755 +/- 0.004794 | 0.372583 +/- 0.005888 |
| electricity | delayed | 336 | 0.0003 | 0.290988 +/- 0.012427 | 0.375494 +/- 0.010503 |
| electricity | extended | 96 | 0.0003 | 0.283107 +/- 0.004982 | 0.372315 +/- 0.005923 |
| electricity | extended | 336 | 0.0003 | 0.290303 +/- 0.013280 | 0.375309 +/- 0.010726 |
| electricity | tuned | 96 | 0.0003 | 0.283107 +/- 0.004982 | 0.372315 +/- 0.005923 |
| electricity | tuned | 336 | 0.0003 | 0.290303 +/- 0.013280 | 0.375309 +/- 0.010726 |

## Interpretation rules

- Negative long-minus-short MSE means longer history helped in that condition.
- Negative interaction means the intervention improved the relative benefit of longer history.
- Improvement at both lengths alone does not establish improved use of long history.
- Three seeds and two datasets cannot establish a universal architectural claim.
- A null result does not rule out training schedules or hyperparameters outside this fixed study.
- The delayed arm holds the baseline-selected LR fixed; it is a schedule ablation, not a fully retuned best-case Transformer.
- Extended changes both the epoch cap and early-stopping allowance; it tests training allowance, not the epoch cap alone.
- DLinear receives three validation-selected LR candidates and at most 20 epochs; this is not equal wall-clock compute or a claim of globally optimal tuning.
- ETTh1 baseline results and test scores were already seen before this prospective extension; describe the study as exploratory, not preregistered.
- Legacy logs lack historical source/data hashes and an independently verified test implementation. New runs use a frozen code snapshot and streaming test aggregation. Report this provenance limitation.
- Validation follows the team's existing loader. If it shuffles or drops an incomplete batch, state that limitation; do not change it silently mid-study.
- GPUs may differ from earlier runs. Seeds are paired indices, not guarantees of identical random trajectories across lengths or hardware.
- This study omits Autoformer, Informer, Traffic, L=192/720 and other forecast horizons from the initial broad proposal. Explain the compute-driven scope reduction.
- The report still needs your paper critique, hypothesis, discussion, limitations, references, and required AI-use disclosure.

## Failures

None recorded.
