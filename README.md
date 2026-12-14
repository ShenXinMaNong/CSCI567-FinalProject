# Final Project — Zeng et al. (AAAI 2023) *Are Transformers Effective for Time Series Forecasting?*

Check-in 2026-10-30（discussion section）。本文件记录目前做到哪一步、还差什么。

2026-12 目录重组为 `ImplementationCode/`（代码、实验、结果）和 `ReportDocument/`（要提交的文档）。
「已完成」和「周五前还要做的」两节是 10/30 check-in 时的状态；最终实验见「最终实验」一节。

## 目录

```
CSCI567-FinalProject/
├── ImplementationCode/                代码、实验、结果
│   ├── code/
│   │   ├── setup.sh                   一键：clone 固定 commit + venv + 打补丁 + 下载数据
│   │   ├── download_data.sh           从 HF 镜像下载 9 个数据集
│   │   ├── patches/                   numpy2 兼容、--seed 参数、流式测试指标、paper 时期的 DLinear.py、修好的 look-back 脚本
│   │   ├── scripts/run_dlinear_etth1.sh   复现 Table 2 的 DLinear/ETTh1 一行（CPU 即可）
│   │   ├── scripts/time_transformer.sh    测 Transformer 每个 epoch 耗时（GPU 上跑）
│   │   ├── scripts/timing_part2.sh, fit_test_a100-20.sh   a100-10 / a100-20 上的测速和显存测试
│   │   ├── scripts/lr_extension.py, lr_extension_report.py   学习率网格扩展的运行脚本和汇总脚本
│   │   ├── scripts/plot_delta_figure.py   逐种子的 MSE(336) − MSE(96) 图
│   │   ├── final_batch/               最终实验 ltsf-final-v1：实验方案、批量运行脚本、启动脚本、运行说明
│   │   ├── time_transformer.ipynb     测速脚本的 Colab/Kaggle 版本
│   │   └── LTSF-Linear/, .venv/, dataset/   被 .gitignore 忽略，用 setup.sh 重建
│   ├── result/
│   │   ├── dlinear_reproduction/      check-in 时的 DLinear/ETTh1 复现结果（txt）
│   │   ├── timing_logs/               a100-10 和 a100-20 上的测速、显存测试日志
│   │   ├── legacy_runs/               最终实验之前的 ETTh1 基线和学习率扫描的汇总
│   │   ├── report_bundle/             最终实验 ltsf-final-v1 的全部结果：96 次运行、表格、图、manifest
│   │   ├── ltsf_results_review/       对 report_bundle 的复核记录
│   │   ├── ltsf_lr_extension_v1/      学习率网格两端各加一个值的 18 次补充运行
│   │   └── figures/                   plot_delta_figure.py 的输出
│   └── notes/
│       ├── jetstream2_setup.md        Jetstream2 实例的配置和使用记录
│       └── compute_estimate.md        实验网格和 GPU-h 估算表
└── ReportDocument/                    要提交的文档和阅读笔记
    ├── proposal/CSCI567_Proposal.pdf  10/9 交的 proposal
    ├── checkin/onepager.tex / .pdf    10/30 带去的 one-page summary（英文）
    ├── report/final.tex / .pdf        最终报告（NeurIPS 2026 模板，neurips_2026.sty 在同一目录）
    ├── notes/
    │   ├── paper_notes.md             三遍阅读笔记、central claim、关键实验、薄弱点、H1 + prediction table
    │   └── seq_len_bug.md             官方 look-back 脚本把 --seq_len 写死成 96 的证据（行号）
    └── paper/                         论文 PDF，只留在本地，不入库：https://arxiv.org/abs/2205.13504
```

## 已完成

| 步骤 | 产出 |
|---|---|
| 1 读 paper | `ReportDocument/notes/paper_notes.md` §1–3（每个人仍要自己读一遍 pass 1–2，把自己的 claim/疑问加进 §2） |
| 2 central claim | `ReportDocument/notes/paper_notes.md` §4，one-pager §1 |
| 3 关键实验 | `ReportDocument/notes/paper_notes.md` §5 |
| 4 critical examination | `ReportDocument/notes/paper_notes.md` §6，`ReportDocument/notes/seq_len_bug.md`，one-pager §2 |
| 5 alternative hypothesis + prediction table | `ReportDocument/notes/paper_notes.md` §7，one-pager §3 |
| 6 跑通代码 | 见下表；环境 Python 3.11 + torch 2.15（CPU），repo commit `0c11366` |
| 7 测速 | 脚本和 notebook 写好，**还没跑**（需要 GPU） |
| 9 one-pager | `ReportDocument/checkin/onepager.pdf`，一页 |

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

1. `scripts/EXP-LookBackWindow/Formers_LookBackWindow.sh`：循环变量 `seq_len` 没有传进去，三个 Transformer 实际全是 L = 96。详见 `ReportDocument/notes/seq_len_bug.md`。
2. `models/DLinear.py` 在 paper 之后改过（issue #39），paper 版初始化为 1/L。两版都保留了。
3. 主 repo 的 test loader `drop_last=False`，`FEDformer/` 子目录里是 `True`：Table 2 里 FEDformer 那列的测试集少了最后一个不满的 batch。

## 周五前还要做的

1. **GPU**：看 Piazza 的 ACCESS 公告，去 access-ci.org 注册 ACCESS ID。
2. **测速**：把 `ImplementationCode/code/time_transformer.ipynb` 传到 Colab / Kaggle（选 GPU runtime）跑一遍，把每行 seconds/epoch 填进 `ImplementationCode/notes/compute_estimate.md`。不要在 Mac 上跑 Transformer。
3. 每人独立读 paper pass 1–2，把 claim / 疑问加进 `ReportDocument/notes/paper_notes.md` §2。
4. 打印 `ReportDocument/checkin/onepager.pdf`。

## 最终实验

| 内容 | 位置 |
|---|---|
| 实验方案（冻结） | `ImplementationCode/code/final_batch/EXPERIMENT_PLAN.md` |
| 批量运行脚本、启动脚本、运行说明 | `ImplementationCode/code/final_batch/` |
| 96 次运行的结果、表格、图 | `ImplementationCode/result/report_bundle/`（`report_table.csv` 是报告结果表的来源） |
| 结果复核记录 | `ImplementationCode/result/ltsf_results_review/` |
| 学习率网格扩展（18 次补充运行） | `ImplementationCode/result/ltsf_lr_extension_v1/README.md` |
| 测速和显存测试日志 | `ImplementationCode/result/timing_logs/` |

模型 checkpoint 没有入库，留在 Jetstream2 实例的 `/workspace` 卷上。

## 怎么重跑

```bash
cd ImplementationCode/code
bash setup.sh                     # 第一次；需要 uv
bash scripts/run_dlinear_etth1.sh head    # 当前 DLinear
bash scripts/run_dlinear_etth1.sh paper   # paper 时期 DLinear
```

结果写到 `ImplementationCode/result/dlinear_reproduction/`。

one-pager：`cd ReportDocument/checkin && tectonic onepager.tex`。
最终报告：`cd ReportDocument/report && tectonic final.tex`。

## 备注

- 项目 guide 规定最终报告的 appendix 必须说明 AI 的使用方式；这里的 notes 和 one-pager 初稿由 Claude 起草，报告里的分析和结论要用自己的话重写。
- Garg et al. (2022) 的 ICL 方案作为备选，之前的计划在聊天记录里。
