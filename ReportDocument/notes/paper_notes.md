# Zeng, Chen, Zhang, Xu (AAAI 2023) — "Are Transformers Effective for Time Series Forecasting?"

Reading notes for the Oct 30 check-in. Structure follows the project guide (steps 2–5).
The guide asks every member to do pass 1 and pass 2 on their own first; add your own
claims / questions to §2 before we merge.

Paper: https://arxiv.org/abs/2205.13504 — Code: https://github.com/cure-lab/LTSF-Linear
(commit `0c11366`, 2024-01-27)

---

## 1. Pass 1 (15 min): problem and headline claim

- **Problem.** Long-term time series forecasting (LTSF): given the last L steps of a
  multivariate series X ∈ ℝ^{L×C}, predict the next T steps, T ∈ {96, 192, 336, 720}.
- **Headline.** A one-layer linear model (LTSF-Linear: Linear / NLinear / DLinear) beats
  five Transformer forecasters (FEDformer, Autoformer, Informer, Pyraformer, LogTrans) on
  nine benchmarks, "by 20% ∼ 50%".
- **Explanation offered.** Self-attention is permutation-invariant, so Transformers lose
  temporal information: they do not improve with a longer look-back window (Fig. 4) and
  are insensitive to shuffling the input (Table 5).
- **Method.** Linear: X̂ = W X per variate, W ∈ ℝ^{T×L}, shared across variates.
  DLinear: moving-average (kernel 25) split into trend + remainder, one linear layer each,
  sum. NLinear: subtract last value, linear, add back.

## 2. Pass 2 (1–2 h): claims and questions

| # | Claim (where) | Our question |
|---|---|---|
| C1 | Table 2: LTSF-Linear beats FEDformer in most cells by 20–50% (multivariate). | Linear uses **L = 336**, Transformers **L = 96** (App. B.2). What happens at equal L, or at each model's best L? |
| C2 | Fig. 4: Transformers' MSE "deteriorates or stays stable" as L grows; Linear improves. Traffic + Electricity, T = 720. | Hyperparameters for the Transformers are the L = 96 defaults. Released script hard-codes `--seq_len 96` and trains 1–3 epochs (see `seq_len_bug.md`). |
| C3 | Table 5: shuffling barely hurts Transformers (Exchange: drop ≈ 0%). Average of 5 runs. | Exchange is nearly a random walk (Repeat ≈ Linear in Table 2), so the useful signal is the last value. That is still order information: Linear relies on it and loses 27–47% when shuffled. The Transformers' Ori. MSE is ~2× Linear's, so they never learned to use the last value, and shuffling has little to remove; this does not by itself implicate attention. On ETTh1 full shuffle drops FEDformer 73% and Autoformer 57% — Transformers **do** use order there. |
| C4 | Table 4: Informer → Att.-Linear → Embed+Linear → Linear improves monotonically. | Each variant trained with the same defaults and L? |
| C5 | Table 3: feeding input from 96 steps earlier ("Far") barely changes Transformer error. | Consistent with "model ignores the look-back" but also with "model under-trained at defaults". |
| C6 | App.: training-data size (Traffic full vs. shortened) does not help Transformers; Table 8 efficiency. | — |
| C7 | §5.3: LTSF depends mainly on capturing trend + periodicity. | Stated as a hypothesis, not tested directly. |

General: Table 2 has **no seeds and no error bars**; only Table 5 reports an average of
5 runs. Several ETTh1 gaps are tiny (T = 96: DLinear 0.375 vs FEDformer 0.376, 0.8%).

## 3. Pass 3: experimental details re-derived from the paper and the code

- **Datasets (Table 1).** ETTh1/2 (7 vars, 17 420 steps, hourly), ETTm1/2 (7, 69 680,
  5-min), Traffic (862, 17 544), Electricity (321, 26 304), Exchange (8, 7 588, daily),
  Weather (21, 52 696, 10-min), ILI (7, 966, weekly).
- **Split.** ETT: 12 / 4 / 4 months (`data_loader.py` borders); others 0.7 / 0.1 / 0.2.
  Inputs are standardized with train-set statistics; MSE/MAE are reported in the
  standardized space.
- **Training (Linear, from the released scripts).** Adam, MSE loss, batch 32 (8–16 on
  some datasets), lr 0.005 on ETTh1 (0.0005–0.001 elsewhere), 10 epochs, early-stopping
  patience 3, lr halved every epoch (`lradj=type1`), fixed seed 2021, `itr 1`.
- **Transformers.** "We adopt their default hyper-parameters" and code from each repo
  (App. B.2). L = 96, label_len 48, d_model 512, 2 encoder / 1 decoder layers.
- **Why 336 vs 96 (App. B.2, verbatim).** "Since LTSF-Linear will be underfitting when
  the input length is short, and LTSF-Transformers tend to overfit on a long lookback
  window size. To compare the best performance of existing LTSF-Transformers with
  LTSF-Linear, we report L=336 for LTSF-Linear and L=96 for Transformers by default."
- **Test-loader protocol differs across models.** Main repo (Linear, Autoformer,
  Informer, Transformer): test `drop_last=False`. `FEDformer/data_provider/data_factory.py`:
  test `drop_last=True` (last partial batch discarded). Pyraformer: `drop_last=False`.
  So the FEDformer column of Table 2 is evaluated on a slightly different test set.
- **DLinear changed after the paper.** Paper-era `DLinear.py` (commit `9d933a8`)
  initializes both linear layers to 1/L (a moving-average predictor) and has an unused
  `Linear_Decoder`; current HEAD uses PyTorch default init. Issue #39: current code does
  not reproduce the Exchange numbers; the old file does. Kept as
  `ImplementationCode/code/patches/DLinear_paper_version.py`.
- **Code vs. today's libraries.** `utils/tools.py` uses `np.Inf` (removed in NumPy 2);
  one-line patch in `ImplementationCode/code/patches/numpy2_compat.patch`. Issue #123 reports drifted
  numbers on torch 2.9.

## 4. Central claim (method / claim / evidence)

- **Method.** LTSF-Linear: one linear layer along time, shared across variates;
  DLinear adds a trend/remainder decomposition, NLinear a last-value normalization.
- **Claim (what + why).** Existing Transformer-based LTSF models are not effective: a
  one-layer linear model forecasts better, *because* permutation-invariant self-attention
  loses temporal information, which is also why Transformers cannot exploit longer
  look-back windows.
- **Evidence.** Table 2 (9 datasets, Linear L = 336 vs Transformers L = 96, single
  run); Fig. 4 / Fig. 6 (MSE vs L); Table 5 (shuffle); Table 4 (Informer → Linear).
- **One sentence.** *A one-layer linear model beats Transformer forecasters on standard
  LTSF benchmarks because self-attention discards temporal order, so Transformers cannot
  use a longer history.*
- Collapse test: if Transformers, properly trained with long L, matched or beat
  DLinear, both the "not effective" result and the "temporal information loss"
  explanation would fall. So this is the central claim.

## 5. Key experiments

| Experiment | Datasets / setting | Supports |
|---|---|---|
| Table 2 main results | 9 datasets; T ∈ {96, 192, 336, 720}; Linear L = 336, Transformers L = 96, repo defaults; 1 run | "what": Linear wins |
| Fig. 4 (+ Fig. 6 appendix) | Traffic, Electricity, T = 720, L from 24 to 720 | "why": Transformers can't use long L |
| Table 5 shuffle | Exchange, ETTh1; Shuf. / Half-Ex.; avg of 5 runs | "why": Transformers ignore order |
| Table 3 Close vs Far | Electricity, Traffic, T = 720 | "why": look-back content barely used |
| Table 4 Informer → Linear | Exchange, ETTh1 | removing attention helps |
| Tables 6–7, 8 | embeddings; data size; efficiency | secondary |

Reproduction targets (DLinear, L = 336): ETTh1 T = 96 → **0.375 / 0.399**; T = 192 →
0.405 / 0.416; T = 336 → 0.439 / 0.443; T = 720 → 0.472 / 0.490. Electricity T = 96 →
0.140 / 0.237 (FEDformer 0.193 / 0.308).

## 6. Critical examination (guide checklist)

| Checklist item | Finding |
|---|---|
| Baselines and tuning | Transformers run with repo defaults, at L = 96; Linear at L = 336 with its own lr per dataset. The asymmetry is justified only by Fig. 4. |
| Randomness | Table 2: single run, seed 2021, no error bars. ETTh1 gaps as small as 0.8%. |
| Datasets / settings | 9 datasets, chosen before results (standard suite). Fig. 4 in the main paper uses 2 datasets × 1 horizon. |
| Metrics / protocol | MSE/MAE on standardized data (fine). FEDformer evaluated with test `drop_last=True`, Linear with `False`: different test sets within one table. |
| Ablations | Table 4 removes attention but keeps the same L = 96 defaults; it does not show that attention *with proper tuning* is useless. |
| Compute fairness | Transformers are much larger; not matched in epochs / lr search. Released look-back script trains 1–3 epochs. |
| Evidence vs. claim | Table 2 shows the "what". The "why" rests on Fig. 4 + Table 5; Table 5 on ETTh1 actually shows large shuffle drops for Transformers (57–73%). |

**Three weakest points.**
1. Look-back asymmetry (336 vs 96) in the main table, justified only by Fig. 4.
2. Fig. 4's Transformer curves come from L = 96-tuned defaults and a short training
   budget; the released script does not even vary L (`seq_len_bug.md`).
3. No variance reported; test protocol not identical across columns.

## 7. Alternative hypothesis (draft)

**H1 — tuning asymmetry / training budget.** Transformers fail to benefit from a longer
look-back window in this paper because they were trained with hyperparameters tuned for
L = 96 and a small epoch budget, not because self-attention discards temporal order.

Does H1 fit every reported result?
- Table 2: yes — Transformers at L = 96 with defaults are simply weaker models here.
- Fig. 4: yes — at fixed lr / epochs, longer inputs add optimization difficulty and
  overfitting, so MSE stays flat or rises.
- Table 5: the Exchange result does not isolate attention. The only useful order signal
  there is the last value, which the Transformers never learned (Ori. MSE ≈ 2× Linear's),
  so shuffling has little to remove. The ETTh1 Shuf. drops (57–73%) show Transformers do
  use order. Half-Ex. is small for every model (incl. Linear, 4.8%) because swapping two
  48-step halves of hourly data keeps the daily phase, so that probe has low power.
- Table 4: yes — removing capacity reduces overfitting under the same defaults.

**Prediction table** (write before running; do not edit after).

| Experiment | Paper's hypothesis predicts | H1 predicts |
|---|---|---|
| A. Transformer × L ∈ {96, 192, 336, 720}, trained to early stopping (≤ 20 epochs, patience 3), lr chosen on validation from {1e-4, 5e-4}, 3 seeds; ETTh1 + Electricity (+ Traffic), T = 720 | MSE flat or rising in L | MSE decreasing in L, at least up to 336 |
| B. Best-L Transformer vs DLinear (L = 336), same protocol | gap stays ≈ 20–50% | gap shrinks substantially; may close on ETTh1 |
| C. DLinear with the same protocol (control) | improves with L | improves with L |
| D. Released script as-is, Electricity T = 720, L ∈ {96, 336, 720} (bug check) | — | three identical curves up to seed noise |

Decision rule: a run "benefits from L" if MSE(L = 336) < MSE(L = 96) for all 3 seeds and
the 95% CI (bootstrap over seeds) excludes 0. Mixed outcome = H1 holds on some datasets
only → report as such.

**Backup H2 — channel independence + normalization.** DLinear's advantage comes from
treating each channel separately and (NLinear) from last-value normalization, which the
Transformers lack; attention is not the problem. Test: vanilla Transformer with / without
channel independence and RevIN on ETTh1 / Weather (CI is infeasible on Electricity and
Traffic with per-step tokens). Keep in reserve; mention at check-in.

## 8. Related work to verify before citing

- PatchTST (Nie et al., ICLR 2023): Transformer with patching + channel independence
  beats DLinear and benefits from L = 336/512. Directly relevant to H1/H2.
- RevIN (Kim et al., ICLR 2022): instance normalization for distribution shift.
- iTransformer (Liu et al., ICLR 2024): attention across variates instead of time.
- TFB (Qiu et al., VLDB 2024) and related re-benchmarks discuss the `drop_last` test
  protocol issue in this benchmark family.
