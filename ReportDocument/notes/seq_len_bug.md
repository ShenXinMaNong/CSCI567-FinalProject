# Hard-coded `--seq_len` in the official look-back-window script

Repo: https://github.com/cure-lab/LTSF-Linear (commit `0c11366`, 2024-01-27)
File: `scripts/EXP-LookBackWindow/Formers_LookBackWindow.sh`

## The lines

```bash
 9  for model_name in Autoformer Informer Transformer
10  do
11  for pred_len in 24 720
12  do
13  for seq_len in 48 72 96 120 144 168 192 336 504 672 720     # loop variable...
14  do
15    python -u run_longExp.py \
16      --is_training 1 \
17      --root_path ./dataset/ \
18      --data_path exchange_rate.csv \
19      --model_id exchange_96_$pred_len \
20      --model $model_name \
21      --data custom \
22      --features M \
23      --seq_len 96 \                                            # ...never used here
24      --label_len 48 \
25      --pred_len $pred_len \
...
33      --itr 1 \
34      --train_epochs 1 >logs/LookBackWindow/$model_name'_exchange_rate'_$seq_len'_'$pred_len.log
```

The same pattern repeats for every dataset block in the file:

| block (line of `--seq_len`) | dataset | value passed | extra |
|---|---|---|---|
| 23 | exchange_rate | `96` | `--train_epochs 1` |
| 44 | electricity | `96` | |
| 64 | traffic | `96` | `--train_epochs 3` |
| 85 | weather | `96` | `--train_epochs 2` |
| 106 | ETTh1 | `96` | |
| 126 | ETTh2 | `96` | |
| 157 | ETTm1 | `96` | loop is `36 48 60 72 144 288` |
| 177 | ETTm2 | `96` | |
| 206 | national_illness | `36` | loop is `26 52 78 104 130 156 208` |

Only the log file name (`..._$seq_len_$pred_len.log`) changes across the loop, so
every "look-back window" run of Autoformer / Informer / Transformer produced by this
script is actually an L = 96 run (L = 36 for ILI).

## What is *not* affected

- `scripts/EXP-LookBackWindow/Linear_DiffWindow.sh` uses `--seq_len $seq_len` correctly.
- `FEDformer/scripts/LookBackWindow.sh` uses `--seq_len $seqLen` correctly.

## How to read this (be careful in the write-up)

- This proves the *released* script cannot reproduce Fig. 4 / Fig. 6 for the three
  vanilla-codebase Transformers. It does **not** prove the authors' own Fig. 4 runs used
  this script; they may have run a correct version and committed a broken one.
- Issues #73 and #86 ask why Linear uses L = 336 while Transformers use L = 96; the
  authors answer by pointing to Fig. 4. Nobody has reported the hard-coded value.
- Cheap test (≈ 2–4 GPU-h): run the script as released for Electricity, T = 720,
  L ∈ {96, 336, 720}; if the three MSEs are identical up to seed noise, the bug is live.
  Then run the fixed script (`ImplementationCode/code/patches/Formers_LookBackWindow_fixed.sh`) and
  compare against the Fig. 4 curve.
- Independently of the bug, the script trains for 1–3 epochs on exchange / traffic /
  weather, with hyperparameters that were tuned at L = 96. That is the basis of H1.
