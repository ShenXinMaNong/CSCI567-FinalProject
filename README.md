# Final Project — Zeng et al. (AAAI 2023) *Are Transformers Effective for Time Series Forecasting?*

Check-in 2026-10-30（discussion section）。本文件记录目前做到哪一步、还差什么。

## 目录

```
FinalProject/
├── CSCI567 Proposal (2).pdf       10/9 交的 proposal
├── checkin/onepager.tex / .pdf    周五带去的 one-page summary（英文）
├── notes/
│   ├── paper_notes.md             三遍阅读笔记、central claim、关键实验、薄弱点、H1 + prediction table
│   ├── seq_len_bug.md             官方 look-back 脚本把 --seq_len 写死成 96 的证据（行号）
│   └── compute_estimate.md        实验网格和 GPU-h 估算表（测速后填）
└── code/
    ├── setup.sh                   一键：clone 固定 commit + venv + 打补丁 + 下载数据
    ├── download_data.sh           从 HF 镜像下载 9 个数据集
    ├── patches/                   numpy2 兼容、--seed 参数、paper 时期的 DLinear.py、修好的 look-back 脚本
    ├── scripts/run_dlinear_etth1.sh   复现 Table 2 的 DLinear/ETTh1 一行（CPU 即可）
    ├── scripts/time_transformer.sh    测 Transformer 每个 epoch 耗时（GPU 上跑）
    ├── time_transformer.ipynb     同上，Colab/Kaggle 版本
    ├── results/                   复现结果（txt）
    └── LTSF-Linear/, .venv/, dataset/   被 .gitignore 忽略，用 setup.sh 重建
```

## 已完成

| 步骤 | 产出 |
|---|---|
| 1 读 paper | `notes/paper_notes.md` §1–3（每个人仍要自己读一遍 pass 1–2，把自己的 claim/疑问加进 §2） |
| 2 central claim | `notes/paper_notes.md` §4，one-pager §1 |
| 3 关键实验 | `notes/paper_notes.md` §5 |
| 4 critical examination | `notes/paper_notes.md` §6，`notes/seq_len_bug.md`，one-pager §2 |
| 5 alternative hypothesis + prediction table | `notes/paper_notes.md` §7，one-pager §3 |
| 6 跑通代码 | 见下表；环境 Python 3.11 + torch 2.15（CPU），repo commit `0c11366` |
| 7 测速 | 脚本和 notebook 写好，**还没跑**（需要 GPU） |
| 9 one-pager | `checkin/onepager.pdf`，一页 |

### 复现结果（DLinear，ETTh1，L = 336，官方脚本设置，seed 2021）

| MSE / MAE | T=96 | T=192 | T=336 | T=720 |
|---|---|---|---|---|
| Paper Table 2 | 0.375 / 0.399 | 0.405 / 0.416 | 0.439 / 0.443 | 0.472 / 0.490 |
| 我们，paper 时期 DLinear（权重初始化 1/L） | 0.373 / 0.396 | 0.419 / 0.431 | 0.460 / 0.459 | 0.480 / 0.494 |
| 我们，当前 DLinear（默认初始化） | 0.384 / 0.405 | 0.443 / 0.450 | 0.447 / 0.448 | 0.504 / 0.515 |

3 个 seed（T = 96）：当前代码 MSE 0.372–0.384（sd 0.007），paper 版 0.373–0.377（sd 0.002）。
当前代码的 seed 波动（3%）比 Table 2 里 DLinear 和 FEDformer 在这一格的差距（0.8%）还大。

结论：pipeline 可信，T = 96 / 720 对得上，T = 192 / 336 差 3–5%，和 issue #39、#123 报告的情况一致。
每个 run 在笔记本 CPU 上只要 7 秒。

### 代码里发现的三件事

1. `scripts/EXP-LookBackWindow/Formers_LookBackWindow.sh`：循环变量 `seq_len` 没有传进去，三个 Transformer 实际全是 L = 96。详见 `notes/seq_len_bug.md`。
2. `models/DLinear.py` 在 paper 之后改过（issue #39），paper 版初始化为 1/L。两版都保留了。
3. 主 repo 的 test loader `drop_last=False`，`FEDformer/` 子目录里是 `True`：Table 2 里 FEDformer 那列的测试集少了最后一个不满的 batch。

## 周五前还要做的

1. **GPU**：看 Piazza 的 ACCESS 公告，去 access-ci.org 注册 ACCESS ID。
2. **测速**：把 `code/time_transformer.ipynb` 传到 Colab / Kaggle（选 GPU runtime）跑一遍，把每行 seconds/epoch 填进 `notes/compute_estimate.md`。不要在 Mac 上跑 Transformer。
3. 每人独立读 paper pass 1–2，把 claim / 疑问加进 `notes/paper_notes.md` §2。
4. 打印 `checkin/onepager.pdf`。

## 怎么重跑

```bash
cd FinalProject/code
bash setup.sh                     # 第一次；需要 uv
bash scripts/run_dlinear_etth1.sh head    # 当前 DLinear
bash scripts/run_dlinear_etth1.sh paper   # paper 时期 DLinear
```

one-pager：`cd checkin && tectonic onepager.tex`。

## 备注

- 项目 guide 规定最终报告的 appendix 必须说明 AI 的使用方式；这里的 notes 和 one-pager 初稿由 Claude 起草，报告里的分析和结论要用自己的话重写。
- Garg et al. (2022) 的 ICL 方案作为备选，之前的计划在聊天记录里。
