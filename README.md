# CSCI 567 Final Project

We examine *Are Transformers Effective for Time Series Forecasting?* (Zeng et al., AAAI 2023,
https://arxiv.org/abs/2205.13504). The paper reports that a one-layer linear model beats Transformer forecasters, and
attributes this to self-attention losing temporal order.

## What we did

- **Read the evidence critically.** The paper's Transformers are trained with default hyperparameters at a look-back
  of 96 steps, while the linear models use 336. We also found that the released look-back script hard-codes
  `--seq_len`, so the look-back never varies for three of the Transformers.
- **Proposed an alternative explanation.** The Transformers fail to benefit from a longer look-back because their
  training setup was chosen for the short one, not because of attention.
- **Tested it.** We trained the vanilla Transformer, with DLinear as a control, on ETTh1 and Electricity at
  look-backs of 96 and 336 steps (horizon 720, 3 seeds), under four training setups: default, tuned learning rate,
  longer training, and delayed learning-rate decay. That is 96 runs, plus 18 follow-up runs with a wider
  learning-rate grid.

## What we found

Tuning the learning rate lowered the Transformer's test error, but in no setup did the longer look-back lower its mean
error. DLinear improved with the longer look-back on both datasets. The result does not support our alternative
explanation. It also does not show that attention is the cause.

## Layout

- [`ImplementationCode/`](ImplementationCode): the code and everything it produced.
    - `code/`: setup script, patches to the paper's code, experiment scripts, and the final study's plan and runner
      (`final_batch/`).
    - `result/`: every run with its logs, the result tables and figures. The report's results table comes from
      `report_bundle/report_table.csv`.
    - `notes/`: compute setup and estimates.
- [`ReportDocument/`](ReportDocument): proposal, check-in summary and the final report.
