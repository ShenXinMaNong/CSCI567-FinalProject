# Compute estimate for H1 (fill in after `scripts/time_transformer.sh`)

Budget: 1 × A100 40 GB, ≈ 100 GPU-h for the semester (guide: ~15 setup, ~35 replicate,
~35 own experiment, rest slack).

## Measured seconds per epoch (Colab / Kaggle / A100 — note which)

| model | dataset | L = 96 | L = 336 | GPU used |
|---|---|---|---|---|
| Autoformer | ETTh1 | | | |
| Informer | ETTh1 | | | |
| Transformer | ETTh1 | | | |
| Autoformer | Electricity | | | |
| Informer | Electricity | | | |
| Transformer | Electricity | | | |
| DLinear | ETTh1 (CPU, M-series Mac) | 0.2 s | 0.2 s | none |

Scale rule of thumb for L not measured: Transformer/Informer ≈ linear in L (ProbSparse) to
quadratic (vanilla); Autoformer ≈ L log L. Measure L = 720 directly if budget allows.

## Grid

| block | runs | epochs per run (≤) | purpose |
|---|---|---|---|
| D. bug check: released script as-is, Electricity, T = 720, L ∈ {96, 336, 720}, 1 model | 3 | 3 (as released) | is the hard-coded L visible in the output? |
| A. 3 models × L ∈ {96, 192, 336, 720} × {ETTh1, Electricity} × 3 seeds × 2 lr | 144 | 20, patience 3 | main prediction |
| A'. same on Traffic, 1 model (Autoformer), 3 seeds, best lr only | 12 | 20 | Fig. 4's other dataset |
| C. DLinear control, same grid | 48 | 10 | sanity |

GPU-hours ≈ Σ_runs (epochs actually run × seconds/epoch) / 3600. With early stopping most
runs stop at 6–10 epochs. ETTh1 runs are cheap; Electricity L = 720 dominates.

Fallbacks if over budget (decide before running, in this order):
1. drop the second lr value on ETTh1 (keep both on Electricity);
2. drop Traffic;
3. drop L = 192.

Run 3 processes concurrently on the A100: these models are ~10 M parameters and do not
saturate the GPU.
