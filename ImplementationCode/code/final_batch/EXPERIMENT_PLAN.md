# Frozen final experiment plan

This is an executable experiment plan, not completed experimental evidence. No new GPU runs were performed while preparing this package.

## Research question and scope

Paper: Zeng et al., *Are Transformers Effective for Time Series Forecasting?*, AAAI 2023, https://arxiv.org/abs/2205.13504.

Separate the empirical claim (simple linear forecasters outperform the compared Transformer models on reported benchmarks) from the proposed explanation (temporal information loss associated with the attention-based design). Our experiment examines a narrower alternative: default training/tuning choices may partly explain failure to benefit from a longer input history.

Study only the released vanilla Transformer and a paper-era DLinear control; ETTh1 and Electricity; input lengths 96 and 336; horizon 720; multivariate-to-multivariate forecasting; seeds 2021, 2022, 2023. Conclusions do not extend to all Transformers, all time series or every figure in the paper.

This replaces the broader preliminary plan involving Autoformer, Informer, Traffic and additional lengths. State the scope reduction explicitly in the report.

## Fixed run matrix

| Phase | Model | Data | Input lengths | Seeds | LR candidates | Training | Runs |
|---|---|---|---|---|---|---|---:|
| Baseline/search | Transformer | ETTh1, Electricity | 96, 336 | 2021-2023 | 0.00003, 0.0001, 0.0003 | cap 10; patience 3; type1 | 36 |
| Extended | Transformer | Both | Both | All 3 | Baseline validation-selected LR for each data/length | fixed 20; patience 20; type1 | 12 |
| Delayed decay | Transformer | Both | Both | All 3 | Same frozen LR as Extended | fixed 20; patience 20; schedule 4 | 12 |
| Linear control/search | Paper-era DLinear | Both | Both | All 3 | 0.001, 0.005, 0.01 | cap 20; patience 3; type1 | 36 |
| Total | | | | | | | **96** |

The previous 18 ETTh1 Transformer logs can be imported after their recorded arguments, final metrics and sample counts pass checks. If the legacy files are absent, those jobs run again: 96 total, or 78 new runs when all 18 are reusable. Do not compare the previous one-epoch timing numbers as final trained-model results.

The DLinear reference rate 0.005 and paper-era file are taken from the team's run_dlinear_etth1.sh and patches/DLinear_paper_version.py. Three candidates are preselected here, not inferred from upcoming test scores. This DLinear arm is a validation-tuned reference, not a strict rerun of every DLinear entry in the paper.

## What is held fixed

- Batch size 32, float32, no automatic mixed precision, Adam as in the repository.
- Transformer: model dimension 512, feed-forward dimension 2048, 8 heads, 2 encoder layers, 1 decoder layer, factor 3, dropout 0.05, timeF embedding, label length 48.
- ETTh1 has 7 channels; Electricity has 321. Data preprocessing, splitting, scaling, loss and validation loader are inherited from the team's code.
- No automatic batch-size reduction, dataset substitution, model reduction or test-driven retries.
- All new configurations receive unique directories, logs, checkpoints and machine-readable results. Original project files are not modified; a frozen source copy is used.
- Requires a 20 GB-class or larger GPU. A100 20 GB reports approximately 20 GiB to PyTorch; the guard is 19 GiB to allow reporting differences. A 10 GB GPU is rejected before training.

## Validation-only selection and comparisons

For each model, dataset and input length, select the learning rate with the smallest **mean of the three seeds' best validation losses**. Ties select the smaller LR. Never select the best seed. Never select a protocol, epoch or LR by test MSE.

Default Transformer = LR 0.0001 in the baseline arm. Tuned Transformer = validation-selected LR in the same arm. Extended and Delayed both freeze that selected rate; they are controlled interventions, not independently retuned best-case models. If an LR grid contains a failed or missing trial, its selection and dependent jobs are blocked rather than silently selecting among survivors.

Checkpoint selection always uses validation loss, including in the two fixed-20-epoch conditions. Training for 20 epochs does not mean testing the epoch-20 checkpoint.

## Prediction table

| Intervention | Prediction consistent with the alternative | Outcome that weakens this particular alternative |
|---|---|---|
| Equal LR search at both input lengths | Relative long-input performance improves | Long-input advantage does not emerge within the fixed candidate grid |
| More training allowance | Long-input performance improves relative to short input | Long-input penalty remains or grows |
| Delayed decay at matched 20-epoch budget | Relative long-input performance improves vs. Extended | No consistent relative improvement |
| DLinear reference | Transformer-DLinear gap may narrow under the interventions | A substantial gap persists in the tested settings |

These are operational predictions, not logical proofs of either attention mechanism or temporal-information loss. Both hypotheses can predict some overlapping outcomes. Finding a long-input gain challenges a strong claim of inability in that setting; not finding it does not prove intrinsic inability.

## Primary estimands

Report both MSE and MAE. Show per-seed results, mean and sample SD (n=3).

For each seed and condition: Delta = test MSE(L=336) - test MSE(L=96). Negative is an advantage for longer history.

For each intervention compute paired difference-in-differences: Delta_after - Delta_before. Negative indicates a more favorable relative effect of longer history. Compare Tuned vs. Default, Extended vs. Tuned, and Delayed vs. Extended. A method helping both input lengths is not by itself evidence of better use of longer history.

The script reports descriptive paired t intervals (df=2), not a claim of confirmatory significance. Three seeds give imprecise uncertainty estimates. Seeds are paired labels; different input shapes can consume RNG differently.

## Implementation and provenance

New runs use the team's run_longExp.py and training loop. Only the final test method is replaced in-process with streaming element-weighted MSE/MAE over all test examples, avoiding storage of full prediction tensors on the host. There is no change to model forward passes during training or validation. The script verifies that test drop_last is false and all test samples were processed. MSE/MAE sums use float64 on CPU. No full prediction arrays are saved.

Per-epoch test evaluation in the legacy training loop is retained to preserve RNG consumption; those printed numbers are ignored for all selections. Validation loader shuffle/drop_last are preserved too. If present, report this validation-protocol limitation rather than changing it midway and reusing old results as if identical.

Before training, the script freezes source hashes, data hashes, protocol and the runner. It records Python, PyTorch, NumPy and GPU information for each invocation. A changed manifest prevents mixing results in the same output directory. Source snapshots and the paper-era DLinear patch are retained.

Legacy logs do not contain historical data/source hashes, verified exit codes or sufficient details to independently audit their streaming metric implementation. Imports are labeled legacy_log, keep copies of their metrics and hashes of the logs, and retain this limitation in the report. Do not describe legacy reuse as bitwise verified reproduction.

This extension was designed after inspecting ETTh1 baseline and LR-sweep test results. Describe it as exploratory and disclose the sequence of decisions. The change from planned patience 3 to patience 20 is intentional to allow later epochs: merely increasing the cap while retaining patience 3 would not necessarily extend training.

## Failure and stopping rules

The study ends after the fixed matrix, regardless of the direction of findings. Failed/OOM/timed-out jobs are listed, not hidden; independent jobs continue. A failed LR grid blocks dependent selections. No automatic hyperparameter changes are made to rescue outcomes. Retry after a technical fix only, using --retry-failed, and report the fix. Interrupted jobs restart from the same seed in a new attempt directory; optimizer-state continuation is not claimed.

Default technical timeout is 4 hours per run. Disk free space must be at least 5 GiB before another job. Running on a 20 GB+ GPU is a prerequisite, not a guarantee against every resource or software failure. A single launch cannot guarantee execution through outages, lost SSH-host processes, disk failures or revoked resources.

No automatic instance shelving/shutdown is performed: the instance is shared and may have other users. Stop it yourself only after checking with the group.

## Outputs for the report

- all_runs.csv: all planned/attempted configurations and failures.
- validation_selections.csv: LR chosen only from validation scores.
- selected_seed_results.csv: each selected seed's final test metrics.
- report_table.csv: mean and sample SD across seeds.
- paired_length_differences.csv, paired_interactions.csv: primary relative-length comparisons.
- ETTh1_comparison.png/.pdf and electricity_comparison.png/.pdf: labeled plots with SD error bars.
- REPORT_RESULTS.md: factual result table, interpretation rules and limitations; not an invented full-paper conclusion.
- frozen_manifest.json, sessions/, source_snapshot/, runs/: audit trail and source.
- completion.json: COMPLETE only when 96 runs and all report groups are complete.
- report_bundle.zip: portable tables, figures, logs, job metadata and provenance. Checkpoints and raw datasets are intentionally excluded from this compact bundle; back them up separately if needed.

## Mapping to the required four-page report

1. **Paper and central claim (~0.5 page):** identify paper and course links (linear models, attention, optimization, generalization); distinguish measured ranking from mechanistic explanation.
2. **Evidence and weaknesses (~1 page):** discuss Table 2, Fig. 4/appendix Fig. 6 and Table 5 as supported by your own paper reading. Cite exact settings. A released-script bug does not prove the published figure was generated by that bug. ETTh1 shuffling degradation is inconsistent with an absolute claim that these models use no order information; do not overstate it.
3. **Alternative (~0.5 page):** tuning/training choices may partly explain weak long-history benefits in the tested architecture. Do not claim that showing lower MSE proves temporal information recovery.
4. **Design (~0.75 page):** compact matrix and prediction table; validation selection, three seeds, fixed evaluation, scope and changes from the preliminary proposal.
5. **Results (~0.75 page):** one main figure plus a compact table of paired length changes. Include variability; state mixed/null findings as such. Move full grids and learning curves to appendix.
6. **Discussion (~0.5 page):** inference strength, two datasets/one Transformer architecture, small seed count, tuning range, validation loader behavior, legacy provenance, finite budgets, GPU differences and prospective follow-up.

References and appendix are outside four pages. Appendix: all hyperparameters, full CSV tables, all failures/technical fixes, source commit/hashes, GitHub link, compute use, who did what, and the course-required AI-use statement. The completed run package supports writing these sections but does not replace the group's reading, reasoning or contributions.

## Sources

- Paper: https://arxiv.org/abs/2205.13504
- Official code: https://github.com/cure-lab/LTSF-Linear
- Team project: https://github.com/ShenXinMaNong/CSCI567-FinalProject
- Team DLinear script: https://github.com/ShenXinMaNong/CSCI567-FinalProject/blob/main/code/scripts/run_dlinear_etth1.sh
- Team paper-era model: https://github.com/ShenXinMaNong/CSCI567-FinalProject/blob/main/code/patches/DLinear_paper_version.py
