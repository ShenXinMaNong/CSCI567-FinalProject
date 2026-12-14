# Run the final study once a 20 GB+ GPU is available

Do not run training on the current shelved instance. Do not delete or resize the old instance or format its workspace volume. This package does not provision a GPU, change cloud credentials, install dependencies or migrate a volume.

## Prerequisites on the GPU server

1. A working 20 GB-class or larger GPU and a CUDA-enabled PyTorch environment. A 10 GB GPU is rejected.
2. The team's installed LTSF-Linear repository, including its --seed patch and delayed LR schedule 4, normally at /workspace/FinalProject/code/LTSF-Linear.
3. The team's code/patches/DLinear_paper_version.py beside the LTSF-Linear directory.
4. Both ETTh1.csv and electricity.csv in LTSF-Linear/dataset or code/dataset, or specify --data-dir.
5. torch, numpy, pandas, scikit-learn and matplotlib in the selected Python environment. The package does not upgrade or replace that environment.
6. The old 18 log files under /workspace/experiments if you want them reused. If unavailable, the script runs the missing configurations again; do not delete old results.

The team's setup.sh reconstructs the base repository and data, but it does not restore all server-only changes or your unpushed experiment logs. Preserve the old workspace first. On a different server/path, pass the repository and dataset paths explicitly.

## Put the two executable files together

Copy ltsf_final_batch.py and start_final_batch.sh into the SAME directory on the GPU server, for example /workspace/final_batch. The accompanying EXPERIMENT_PLAN.md and this file are documentation and may also be copied there. Do not put clouds.yaml or private SSH keys into this directory or GitHub.

If using Windows, these files initially exist on the computer running Codex, not automatically on the remote GPU server. Upload them through VS Code Remote SSH or scp, or open the launcher and Python file and copy their full contents into files on the server. No download URL for the private project is embedded.

If the ORIGINAL ltsf server is restored and its IP is still 149.165.151.16, download ltsf_final_package.zip to your Windows Downloads folder, then run this in LOCAL WSL:

```bash
scp -i ~/.ssh/id_ed25519 /mnt/c/Users/chang/Downloads/ltsf_final_package.zip ubuntu@149.165.151.16:/workspace/
```

After connecting to that server, extract the package once:

```bash
source /workspace/env.sh
python -m zipfile -e /workspace/ltsf_final_package.zip /workspace/final_batch
```

For a NEW server, replace the address with its actual IP and first restore the project/data environment. Uploading this package alone does not migrate the old workspace or install PyTorch. Keep the original instance and volume intact.

## Start once

Run these in the REMOTE server terminal (ubuntu@...), not your local WSL terminal:

```bash
cd /workspace/final_batch
bash start_final_batch.sh
```

If paths differ:

```bash
LTSF_PYTHON=/path/to/venv/bin/python \
LTSF_OUTPUT=/path/to/experiments/ltsf-final-v1 \
bash start_final_batch.sh \
  --repo /path/to/FinalProject/code/LTSF-Linear \
  --data-dir /path/to/dataset \
  --legacy-root /path/to/old/experiments
```

All paths above are examples for an alternate installation. For the original ltsf layout use the short default command.

The launcher uses nohup and a detached input stream. After verifying progress, you may disconnect SSH and close VS Code. The GPU instance MUST remain active. This is process detachment, not automatic cloud recovery or a scheduler reservation.

## Check progress

```bash
tail -f /workspace/experiments/ltsf-final-v1/console.log
```

Ctrl+C here only stops tail, not the detached batch. This differs from running the training loop directly in the foreground.

For the current run's detailed log, use the train.log path printed on its START line. The top-level console prints one START and END per run, not each epoch.

At the end:

```bash
cat /workspace/experiments/ltsf-final-v1/completion.json
cat /workspace/experiments/ltsf-final-v1/REPORT_RESULTS.md
```

Only status COMPLETE means all 96 planned runs, report groups and figures are present. INCOMPLETE and any failure must be investigated or explicitly reported; it is not a valid success marker. REPORT_ERROR with plot_error.txt means figures failed even if all training finished; fix plotting and regenerate the report without repeating training.

## Resume

After a disconnect alone, do not relaunch: the process should still be running. Use the progress command first. After an actual process stop, run the same launcher with the same output path; completed jobs are skipped. An interrupted job without a final result restarts from its seed in a separate attempt directory.

After fixing a recorded technical failure:

```bash
cd /workspace/final_batch
bash start_final_batch.sh --retry-failed
```

Do not change the protocol, source snapshot, datasets or runner within an existing study output. The manifest prevents this. For a justified change use a new output directory and disclose the deviation; never replace a failed result with an undisclosed changed setting.

## Report and backup

No additional training is needed just to regenerate summaries/figures:

```bash
source /workspace/env.sh
python /workspace/final_batch/ltsf_final_batch.py --report-only
```

Download this file from the GPU server to your own computer when complete:

```text
/workspace/experiments/ltsf-final-v1/report_bundle.zip
```

Also keep the source snapshot/manifest and any checkpoints you need. The compact zip includes all batch logs and imported legacy log metadata, but legacy original logs remain at their recorded paths and should be backed up too. The zip excludes raw datasets and checkpoint weights.

The four-page report still requires your group's interpretation, critique, references, contributions and AI disclosure. See EXPERIMENT_PLAN.md for the section-by-section mapping. Do not submit the generated factual result summary as if it were a finished research report.

The authoring machine validated log parsing, run counts, validation-only selection, failure handling, numerical aggregation and archive generation using synthetic fixtures. It did not have a GPU/PyTorch/matplotlib environment and did not execute actual training or visually verify generated scientific figures. Those checks must occur on the target server. Synthetic fixtures are temporary test data and are not included as experimental results.

Once the batch has ended, confirm no group member is using the server before shelving it from LOCAL WSL. This package never shelves a shared server automatically.
