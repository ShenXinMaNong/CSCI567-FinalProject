#!/usr/bin/env python3
"""Frozen, resumable LTSF study. Uses the team's existing repository and data.

No cloud provisioning, volume operations, package installation, or shutdowns.
Run this on the GPU server, not in Windows PowerShell.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics as st
import subprocess
import sys
import time
import traceback
import zipfile
from collections import defaultdict
from datetime import datetime, timezone

VERSION = "ltsf-final-v1"
PROTOCOL = {
    "version": VERSION,
    "datasets": ["ETTh1", "electricity"], "lengths": [96, 336],
    "seeds": [2021, 2022, 2023], "horizon": 720, "batch_size": 32,
    "transformer_lrs": [0.00003, 0.0001, 0.0003],
    "dlinear_lrs": [0.001, 0.005, 0.01],
    "baseline": {"epochs": 10, "patience": 3, "schedule": "type1"},
    "extended": {"epochs": 20, "patience": 20, "schedule": "type1"},
    "delayed": {"epochs": 20, "patience": 20, "schedule": "4"},
    "dlinear": {"epochs": 20, "patience": 3, "schedule": "type1"},
    "selection": "Mean best validation loss over all three seeds, separately per dataset and length; ties choose lower LR.",
    "extended_and_delayed_lr": "Frozen to the baseline validation-selected LR; not retuned for each new schedule.",
    "test_metric": "Full test set, element-weighted MSE/MAE, streaming float64 accumulation.",
    "validation": "Preserve repository validation loader and training behavior, including shuffle/drop_last if present.",
    "dlinear_variant": "Team paper-era patch, including its original initialization and unused decoder layer.",
    "failure_policy": "Record failure, continue independent runs, no automatic batch-size/LR/model changes.",
    "planned_runs": 96,
    "minimum_vram_gib": 19.0,
}
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def now():
    return datetime.now(timezone.utc).isoformat()


def process_stamp(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        # Account for spaces in the parenthesized process name.
        return text.rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def config(model, dataset, length, seed, lr, arm):
    settings = PROTOCOL["dlinear" if model == "DLinear" else arm]
    return dict(model=model, dataset=dataset, length=length, seed=seed,
                lr=lr, arm=arm, **settings)


def key(c):
    return f"{c['model']}_{c['dataset']}_L{c['length']}_S{c['seed']}_LR{c['lr']:g}_{c['arm']}"


def parse_log(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    vals = [(int(ep), float(v)) for ep, v in re.findall(
        rf"Epoch:\s*(\d+),[^\n]*?Vali Loss:\s*({NUMBER})", text)]
    tests = re.findall(rf"^mse:\s*({NUMBER}),\s*mae:\s*({NUMBER})", text, re.M)
    if not vals or not tests:
        raise ValueError("Missing validation history or final test metrics")
    best_epoch, best_val = min(vals, key=lambda x: (x[1], x[0]))
    mse, mae = map(float, tests[-1])
    if not all(math.isfinite(x) and x >= 0 for x in [best_val, mse, mae]):
        raise ValueError("Non-finite or negative metrics")
    args = {}
    match = re.search(r"Namespace\(([^\n]*)\)", text)
    if match:
        call = ast.parse("Namespace(" + match[1] + ")", mode="eval").body
        args = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    counts = {name: int(n) for name, n in re.findall(r"^(train|val|test)\s+(\d+)\s*$", text, re.M)}
    return dict(best_val=best_val, best_epoch=best_epoch,
                epochs_run=max(ep for ep, _ in vals), mse=mse, mae=mae,
                validation_history=vals, args=args, counts=counts)


def legacy_candidates(root):
    root = Path(root)
    paths = [root / "leonard-etth1-vbrV9P/train.log",
             root / "leonard-etth1-L336-jJo2EH/train.log"]
    paths += sorted(root.glob("leonard-baseline-L*-S*/train.log"))
    paths += sorted((root / "leonard-lr-sweep-OmiQ4H").glob("L*/train.log"))
    return [p for p in paths if p.is_file()]


def import_legacy(legacy_root, output):
    candidates = defaultdict(list)
    rejected = []
    for path in legacy_candidates(legacy_root):
        try:
            r = parse_log(path)
            a = r["args"]
            required = dict(model="Transformer", data="ETTh1", pred_len=720,
                            features="M", label_len=48, batch_size=32,
                            train_epochs=10, patience=3, lradj="type1", itr=1,
                            d_model=512, n_heads=8, d_ff=2048, dropout=0.05,
                            e_layers=2, d_layers=1, factor=3, enc_in=7,
                            dec_in=7, c_out=7, embed="timeF", embed_type=0,
                            activation="gelu", use_amp=False, individual=False,
                            train_only=False, use_gpu=True, num_workers=2)
            if any(a.get(k) != v for k, v in required.items()):
                raise ValueError("Configuration does not match frozen baseline")
            if a.get("seq_len") not in PROTOCOL["lengths"] or a.get("seed") not in PROTOCOL["seeds"]:
                raise ValueError("Unexpected length or seed")
            if a.get("learning_rate") not in PROTOCOL["transformer_lrs"]:
                raise ValueError("Unexpected learning rate")
            if r["epochs_run"] > 10 or r["counts"].get("test") != 2161:
                raise ValueError("Unexpected epoch count or test sample count")
            c = config("Transformer", "ETTh1", a["seq_len"], a["seed"], a["learning_rate"], "baseline")
            r.update(config=c, status="complete", origin="legacy_log",
                     log_path=str(path.resolve()), legacy_log_sha256=digest(path),
                     seconds=None, hardware="Not recorded in legacy log",
                     provenance_note="Final metrics observed; historical exit code, code/data hashes and metric implementation are not independently verifiable.")
            candidates[key(c)].append(r)
        except Exception as exc:
            rejected.append(dict(path=str(path), reason=str(exc)))
    dump(output / "legacy_rejected.json", rejected)
    for run_key, items in candidates.items():
        result_path = output / "runs" / run_key / "result.json"
        if result_path.exists():
            continue
        if len(items) != 1:
            raise ValueError(f"Multiple legacy logs for {run_key}; resolve duplicates instead of choosing by outcome")
        original = Path(items[0]["log_path"])
        backup = output / "legacy_logs" / (run_key + ".log")
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, backup)
        items[0]["original_log_path"] = str(original)
        items[0]["log_path"] = str(backup)
        dump(result_path, items[0])
    print(f"Validated {sum(len(v) for v in candidates.values())} legacy logs; rejected {len(rejected)}", flush=True)


def command(c, run_dir, dataset_dir, model_id):
    channels = 7 if c["dataset"] == "ETTh1" else 321
    pairs = {
        "is_training": 1, "root_path": str(dataset_dir) + os.sep,
        "data_path": c["dataset"] + ".csv", "model_id": model_id,
        "model": c["model"], "data": "ETTh1" if channels == 7 else "custom",
        "features": "M", "seq_len": c["length"], "label_len": 48, "pred_len": 720,
        "e_layers": 2, "d_layers": 1, "factor": 3, "enc_in": channels,
        "dec_in": channels, "c_out": channels, "d_model": 512, "n_heads": 8,
        "d_ff": 2048, "dropout": 0.05, "embed": "timeF", "embed_type": 0,
        "activation": "gelu", "loss": "mse", "freq": "h",
        "train_epochs": c["epochs"], "patience": c["patience"], "batch_size": 32,
        "learning_rate": c["lr"], "lradj": c["schedule"], "seed": c["seed"],
        "itr": 1, "num_workers": 2, "des": c["arm"],
        "checkpoints": str(run_dir / "checkpoints"),
    }
    return [part for name, value in pairs.items() for part in ("--" + name, str(value))]


def worker(job_path):
    """Use upstream training/model code; only final test storage is overridden."""
    import runpy
    import numpy as np
    import torch
    job = json.loads(Path(job_path).read_text())
    source = Path(job["source"])
    sys.path.insert(0, str(source))
    os.chdir(job["cwd"])
    if not hasattr(np, "Inf"):
        np.Inf = np.inf
    from exp.exp_main import Exp_Main

    def streaming_test(self, setting, test=0):
        if test:
            raise RuntimeError("Unexpected checkpoint-reload test path")
        data, loader = self._get_data(flag="test")
        if getattr(loader, "drop_last", True):
            raise RuntimeError("Test loader must include the last partial batch")
        self.model.eval()
        count, samples, square_sum, absolute_sum = 0, 0, 0.0, 0.0
        with torch.no_grad():
            for x, y, xm, ym in loader:
                x = x.float().to(self.device)
                y = y.float().to(self.device)
                xm = xm.float().to(self.device)
                ym = ym.float().to(self.device)
                decoder = torch.cat([y[:, :self.args.label_len, :],
                                     torch.zeros_like(y[:, -self.args.pred_len:, :])], dim=1)
                pred = self.model(x) if "Linear" in self.args.model else self.model(x, xm, decoder, ym)
                f_dim = -1 if self.args.features == "MS" else 0
                pred = pred[:, -self.args.pred_len:, f_dim:]
                truth = y[:, -self.args.pred_len:, f_dim:]
                if pred.shape != truth.shape:
                    raise RuntimeError(f"Prediction/target shape mismatch: {pred.shape} vs {truth.shape}")
                diff = (pred.detach().cpu().double() - truth.detach().cpu().double())
                square_sum += diff.square().sum().item()
                absolute_sum += diff.abs().sum().item()
                count += diff.numel()
                samples += diff.shape[0]
        if count == 0 or samples != len(data):
            raise RuntimeError(f"Incomplete test evaluation: {samples}/{len(data)} samples")
        mse, mae = square_sum / count, absolute_sum / count
        print(f"mse:{mse}, mae:{mae}", flush=True)
        print(f"FINAL_TEST_SAMPLES={samples} FINAL_TEST_ELEMENTS={count}", flush=True)
        return mse, mae

    Exp_Main.test = streaming_test
    # Keep upstream validation calls (including per-epoch test evaluation) unchanged:
    # removing loader iteration could alter RNG consumption and baseline comparability.
    sys.argv = [str(source / "run_longExp.py"), *job["argv"]]
    runpy.run_path(str(source / "run_longExp.py"), run_name="__main__")


def snapshot(repo, output, data_dir):
    source = output / "source_snapshot"
    marker = source / ".snapshot_complete"
    if source.exists() and not marker.exists():
        raise RuntimeError(f"An incomplete source snapshot exists at {source}. Use a new --output directory; no files were deleted.")
    if not source.exists():
        source.mkdir()
        for name in ["models", "layers", "exp", "utils", "data_provider"]:
            shutil.copytree(repo / name, source / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(repo / "run_longExp.py", source / "run_longExp.py")
        patch = repo.parent / "patches" / "DLinear_paper_version.py"
        if not patch.is_file():
            raise RuntimeError(f"Required team paper-era DLinear file missing: {patch}")
        shutil.copy2(source / "models/DLinear.py", output / "original_DLinear.py")
        shutil.copy2(patch, source / "models/DLinear.py")
        compile((source / "run_longExp.py").read_text(), "run_longExp.py", "exec")
        marker.write_text(now())
    hashes = {str(p.relative_to(source)): digest(p) for p in sorted(source.rglob("*.py"))}
    hashes["batch_runner"] = digest(Path(__file__))
    for dataset in PROTOCOL["datasets"]:
        hashes["dataset/" + dataset + ".csv"] = digest(data_dir / (dataset + ".csv"))
    return source, hashes


def validate_source(source):
    main_text = (source / "run_longExp.py").read_text()
    if not re.search(r"add_argument\(\s*['\"]--seed['\"]", main_text):
        raise RuntimeError("Repository must contain the team's --seed patch")
    if "args.seed" not in main_text:
        raise RuntimeError("Seed argument exists but is not applied")
    tools = (source / "utils/tools.py").read_text()
    if "args.lradj == '4'" not in tools and 'args.lradj == "4"' not in tools:
        raise RuntimeError("Required delayed schedule '4' is missing")
    if "epoch < 15" not in tools:
        raise RuntimeError("Schedule '4' must preserve the documented epoch-15 threshold")


def record_list(output):
    return [json.loads(p.read_text()) for p in sorted((output / "runs").glob("*/result.json"))]


def select_lr(records, model, dataset, length):
    arm = "baseline" if model == "Transformer" else "control"
    rates = PROTOCOL["transformer_lrs" if model == "Transformer" else "dlinear_lrs"]
    scored = []
    for lr in rates:
        runs = [r for r in records if r["status"] == "complete" and all(
            r["config"][k] == v for k, v in dict(model=model, dataset=dataset, length=length, lr=lr, arm=arm).items())]
        if len(runs) != 3 or {r["config"]["seed"] for r in runs} != set(PROTOCOL["seeds"]):
            return None
        scored.append((st.mean(r["best_val"] for r in runs), lr))
    return min(scored)[1]


def run_one(c, args, source, data_dir, hardware):
    run_dir = args.output / "runs" / key(c)
    result_file = run_dir / "result.json"
    if result_file.exists():
        previous = json.loads(result_file.read_text())
        if previous["status"] == "complete" or not args.retry_failed:
            print(f"SKIP {key(c)} [{previous['status']}]", flush=True)
            return
    if shutil.disk_usage(args.output).free < 5 * 1024 ** 3:
        raise RuntimeError("Less than 5 GiB disk space available; stopping before another run")
    run_dir.mkdir(parents=True, exist_ok=True)
    attempts = sorted(run_dir.glob("attempt-*"))
    attempt = run_dir / f"attempt-{len(attempts) + 1:03d}"
    attempt.mkdir()
    argv = command(c, attempt, data_dir, VERSION + "_" + key(c))
    job = dict(source=str(source), cwd=str(attempt), argv=argv, config=c)
    dump(attempt / "job.json", job)
    log = attempt / "train.log"
    print(f"START {key(c)} -> {log}", flush=True)
    start = time.monotonic()
    env = os.environ.copy()
    env.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(attempt / "job.json")]
    with log.open("w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                                start_new_session=(os.name != "nt"))
        dump(args.output / "active_worker.json", dict(pid=proc.pid, stamp=process_stamp(proc.pid),
                                                      job=str(attempt / "job.json"), utc=now()))
        try:
            code = proc.wait(timeout=args.run_timeout_hours * 3600)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            code = 124
    (args.output / "active_worker.json").unlink(missing_ok=True)
    r = dict(config=c, status="failed", origin="batch", log_path=str(log),
             seconds=time.monotonic() - start, hardware=hardware, exit_code=code)
    try:
        if code != 0:
            raise RuntimeError(f"Worker exit code {code}")
        r.update(parse_log(log))
        if r["epochs_run"] > c["epochs"]:
            raise RuntimeError("Unexpected number of epochs")
        if c["arm"] in ("extended", "delayed") and r["epochs_run"] != 20:
            raise RuntimeError("Fixed-budget condition did not complete all 20 epochs")
        r["status"] = "complete"
    except Exception as exc:
        text = log.read_text(errors="replace")
        r["error"] = str(exc)
        r["failure_type"] = "cuda_oom" if "out of memory" in text.lower() else "run_error"
    dump(result_file, r)
    print(f"END {key(c)} [{r['status']}] seconds={r['seconds']:.1f}", flush=True)


def report(output):
    records = record_list(output)
    flat = []
    for r in records:
        c = r["config"]
        flat.append({**c, **{k: r.get(k, "") for k in
            ["status", "origin", "best_val", "best_epoch", "epochs_run", "mse", "mae", "seconds", "hardware", "log_path", "error"]}})
    write_csv(output / "all_runs.csv", flat)
    selections, selected = [], []
    for dataset in PROTOCOL["datasets"]:
        for length in PROTOCOL["lengths"]:
            for model in ["Transformer", "DLinear"]:
                lr = select_lr(records, model, dataset, length)
                selections.append(dict(model=model, dataset=dataset, length=length,
                                       selected_lr=lr, rule="mean best validation loss across 3 seeds"))
                for condition, arm, rate in (
                    [("default", "baseline", 0.0001), ("tuned", "baseline", lr),
                     ("extended", "extended", lr), ("delayed", "delayed", lr)]
                    if model == "Transformer" else [("DLinear", "control", lr)]):
                    if rate is None:
                        continue
                    for r in records:
                        if r["status"] == "complete" and all(r["config"][k] == v for k, v in
                            dict(model=model, dataset=dataset, length=length, lr=rate, arm=arm).items()):
                            selected.append(dict(dataset=dataset, condition=condition, length=length,
                                                 seed=r["config"]["seed"], lr=rate, mse=r["mse"], mae=r["mae"],
                                                 best_epoch=r["best_epoch"], origin=r["origin"]))
    write_csv(output / "validation_selections.csv", selections)
    write_csv(output / "selected_seed_results.csv", selected)
    grouped = defaultdict(list)
    for r in selected:
        grouped[r["dataset"], r["condition"], r["length"]].append(r)
    means = []
    for (dataset, condition, length), runs in sorted(grouped.items()):
        if len(runs) == 3 and {r["seed"] for r in runs} == set(PROTOCOL["seeds"]):
            means.append(dict(dataset=dataset, condition=condition, length=length,
                              lr=runs[0]["lr"], n=3,
                              mse_mean=st.mean(r["mse"] for r in runs), mse_sd=st.stdev(r["mse"] for r in runs),
                              mae_mean=st.mean(r["mae"] for r in runs), mae_sd=st.stdev(r["mae"] for r in runs)))
    write_csv(output / "report_table.csv", means)
    lookup = {(r["dataset"], r["condition"], r["length"], r["seed"]): r for r in selected}
    deltas = []
    for dataset in PROTOCOL["datasets"]:
        for condition in ["default", "tuned", "extended", "delayed", "DLinear"]:
            for seed in PROTOCOL["seeds"]:
                short = lookup.get((dataset, condition, 96, seed))
                long = lookup.get((dataset, condition, 336, seed))
                if short and long:
                    deltas.append(dict(dataset=dataset, condition=condition, seed=seed,
                                       mse_long_minus_short=long["mse"] - short["mse"],
                                       mae_long_minus_short=long["mae"] - short["mae"]))
    write_csv(output / "paired_length_differences.csv", deltas)
    interactions = []
    delta_map = {(r["dataset"], r["condition"], r["seed"]): r["mse_long_minus_short"] for r in deltas}
    for dataset in PROTOCOL["datasets"]:
        for before, after in [("default", "tuned"), ("tuned", "extended"), ("extended", "delayed")]:
            values = []
            for seed in PROTOCOL["seeds"]:
                a, b = (dataset, before, seed), (dataset, after, seed)
                if a in delta_map and b in delta_map:
                    values.append(delta_map[b] - delta_map[a])
            if len(values) == 3:
                sd = st.stdev(values)
                half = 4.30265273 * sd / math.sqrt(3)
                interactions.append(dict(dataset=dataset, contrast=f"{after}_minus_{before}", n=3,
                                         mean=st.mean(values), sd=sd,
                                         descriptive_t95_low=st.mean(values)-half,
                                         descriptive_t95_high=st.mean(values)+half))
    write_csv(output / "paired_interactions.csv", interactions)
    completed = sum(r["status"] == "complete" for r in records)
    failed = [r for r in records if r["status"] != "complete"]
    complete = completed == 96 and not failed and len(means) == 20
    state = "COMPLETE" if complete else "INCOMPLETE"
    lines = [f"# LTSF study: {state}", "", f"Completed: {completed}/96. Failed: {len(failed)}.",
             "", "MSE/MAE use held-out test data; lower is better. SD is sample SD across seeds, not standard error.",
             "Learning rates are selected only by mean best validation loss. All conditions are reported; no protocol is selected by test performance.",
             "", "| Dataset | Condition | Input | LR | Test MSE mean +/- SD | Test MAE mean +/- SD |",
             "|---|---|---:|---:|---:|---:|"]
    for r in means:
        lines.append(f"| {r['dataset']} | {r['condition']} | {r['length']} | {r['lr']:g} | {r['mse_mean']:.6f} +/- {r['mse_sd']:.6f} | {r['mae_mean']:.6f} +/- {r['mae_sd']:.6f} |")
    lines += ["", "## Interpretation rules", "",
              "- Negative long-minus-short MSE means longer history helped in that condition.",
              "- Negative interaction means the intervention improved the relative benefit of longer history.",
              "- Improvement at both lengths alone does not establish improved use of long history.",
              "- Three seeds and two datasets cannot establish a universal architectural claim.",
              "- A null result does not rule out training schedules or hyperparameters outside this fixed study.",
              "- The delayed arm holds the baseline-selected LR fixed; it is a schedule ablation, not a fully retuned best-case Transformer.",
              "- Extended changes both the epoch cap and early-stopping allowance; it tests training allowance, not the epoch cap alone.",
              "- DLinear receives three validation-selected LR candidates and at most 20 epochs; this is not equal wall-clock compute or a claim of globally optimal tuning.",
              "- ETTh1 baseline results and test scores were already seen before this prospective extension; describe the study as exploratory, not preregistered.",
              "- Legacy logs lack historical source/data hashes and an independently verified test implementation. New runs use a frozen code snapshot and streaming test aggregation. Report this provenance limitation.",
              "- Validation follows the team's existing loader. If it shuffles or drops an incomplete batch, state that limitation; do not change it silently mid-study.",
              "- GPUs may differ from earlier runs. Seeds are paired indices, not guarantees of identical random trajectories across lengths or hardware.",
              "- This study omits Autoformer, Informer, Traffic, L=192/720 and other forecast horizons from the initial broad proposal. Explain the compute-driven scope reduction.",
              "- The report still needs your paper critique, hypothesis, discussion, limitations, references, and required AI-use disclosure.",
              "", "## Failures", ""]
    lines += [f"- {key(r['config'])}: {r.get('error', 'unknown')} ({r['log_path']})" for r in failed] or ["None recorded."]
    (output / "REPORT_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for dataset in PROTOCOL["datasets"]:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
            conditions = ["default", "tuned", "extended", "delayed", "DLinear"]
            for length, offset in [(96, -0.08), (336, 0.08)]:
                points = {r["condition"]: r for r in means if r["dataset"] == dataset and r["length"] == length}
                xs = [i + offset for i, c in enumerate(conditions) if c in points]
                for ax, metric in zip(axes, ["mse", "mae"]):
                    ax.errorbar(xs, [points[c][metric+"_mean"] for c in conditions if c in points],
                                yerr=[points[c][metric+"_sd"] for c in conditions if c in points],
                                fmt="o", capsize=4, label=f"L={length}")
                    ax.set_xticks(range(5), conditions, rotation=25)
                    ax.set_ylabel(f"Test {metric.upper()} (mean +/- sample SD)")
                    ax.set_title(dataset)
                    ax.grid(axis="y", alpha=0.25)
                    ax.legend()
            fig.savefig(output / f"{dataset}_comparison.png", dpi=180)
            fig.savefig(output / f"{dataset}_comparison.pdf")
            plt.close(fig)
        (output / "plot_error.txt").unlink(missing_ok=True)
    except Exception:
        (output / "plot_error.txt").write_text(traceback.format_exc())
        if complete:
            complete = False
            state = "REPORT_ERROR"
            report_path = output / "REPORT_RESULTS.md"
            report_path.write_text(report_path.read_text().replace(
                "# LTSF study: COMPLETE", "# LTSF study: REPORT_ERROR", 1)
                + "\nTraining finished, but figure generation failed. See plot_error.txt and regenerate reports.\n",
                encoding="utf-8")
    dump(output / "completion.json", dict(status=state, completed=completed, expected=96,
                                           failed=len(failed), updated_utc=now()))
    bundle = output / "report_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.iterdir()):
            if path.is_file() and path.suffix.lower() in {".csv", ".md", ".png", ".pdf", ".json", ".txt"}:
                archive.write(path, path.name)
        for path in sorted((output / "runs").rglob("*")):
            if path.is_file() and path.name in {"train.log", "result.json", "job.json"}:
                archive.write(path, path.relative_to(output))
        for path in sorted((output / "sessions").glob("*.json")):
            archive.write(path, path.relative_to(output))
        for path in sorted((output / "legacy_logs").glob("*.log")):
            archive.write(path, path.relative_to(output))
    print(f"{state}: {completed}/96 complete; report: {output / 'REPORT_RESULTS.md'}", flush=True)
    return complete


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("/workspace/FinalProject/code/LTSF-Linear"))
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--output", type=Path, default=Path("/workspace/experiments/ltsf-final-v1"))
    p.add_argument("--legacy-root", type=Path, default=Path("/workspace/experiments"))
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--run-timeout-hours", type=float, default=4)
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.plan_only:
        print(json.dumps(PROTOCOL, indent=2))
        return
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        raise SystemExit(0 if report(args.output) else 2)
    # POSIX lock is released automatically after exit/crash; no stale lock to delete.
    if os.name != "posix":
        raise SystemExit("Run on the Linux GPU server, not in Windows PowerShell")
    import fcntl
    lock = (args.output / ".batch.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another batch is already using this output directory")
    active_file = args.output / "active_worker.json"
    if active_file.exists():
        active = json.loads(active_file.read_text())
        if active.get("stamp") and process_stamp(active["pid"]) == active["stamp"]:
            raise SystemExit(f"An earlier worker is still active: PID {active['pid']}. Inspect its log before resuming.")
    args.repo = args.repo.resolve()
    if not (args.repo / "run_longExp.py").is_file():
        raise SystemExit(f"Repository not found: {args.repo}. Set --repo to the installed LTSF-Linear directory.")
    choices = [args.data_dir] if args.data_dir else [args.repo / "dataset", args.repo.parent / "dataset"]
    data_dir = next((d.resolve() for d in choices if d and all((d / (x + ".csv")).is_file() for x in PROTOCOL["datasets"])), None)
    if data_dir is None:
        raise SystemExit("ETTh1.csv and electricity.csv must both exist in --data-dir. No data is downloaded automatically.")
    import torch
    import numpy
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this Python environment. No CPU fallback is allowed.")
    prop = torch.cuda.get_device_properties(0)
    if prop.total_memory / 1024**3 < PROTOCOL["minimum_vram_gib"]:
        raise SystemExit("This study requires a 20 GB-class or larger GPU. No training was started.")
    hardware = f"{prop.name}; VRAM={prop.total_memory / 1024**3:.2f} GiB"
    source, hashes = snapshot(args.repo, args.output, data_dir)
    validate_source(source)
    frozen = dict(protocol=PROTOCOL, hashes=hashes, dataset_directory=str(data_dir))
    manifest = args.output / "frozen_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen protocol/source/data changed. Use a new output directory; do not mix studies.")
    dump(manifest, frozen)
    sessions = args.output / "sessions"
    dump(sessions / f"{time.time_ns()}.json", dict(utc=now(), hardware=hardware,
         python=sys.version, torch=torch.__version__, numpy=numpy.__version__, repo=str(args.repo)))
    import_legacy(args.legacy_root, args.output)
    # One planned, relatively demanding run comes first; no separate discarded pilot.
    baseline = [config("Transformer", d, L, s, lr, "baseline") for d in PROTOCOL["datasets"]
                for L in PROTOCOL["lengths"] for lr in PROTOCOL["transformer_lrs"] for s in PROTOCOL["seeds"]]
    baseline.sort(key=lambda c: (not (c["dataset"] == "electricity" and c["length"] == 336 and c["lr"] == 0.0001 and c["seed"] == 2021), key(c)))
    try:
        for c in baseline:
            run_one(c, args, source, data_dir, hardware)
        for d in PROTOCOL["datasets"]:
            for L in PROTOCOL["lengths"]:
                lr = select_lr(record_list(args.output), "Transformer", d, L)
                if lr is None:
                    print(f"BLOCKED: complete baseline LR grid required for {d} L={L}", flush=True)
                    continue
                for arm in ["extended", "delayed"]:
                    for seed in PROTOCOL["seeds"]:
                        run_one(config("Transformer", d, L, seed, lr, arm), args, source, data_dir, hardware)
        for d in PROTOCOL["datasets"]:
            for L in PROTOCOL["lengths"]:
                for lr in PROTOCOL["dlinear_lrs"]:
                    for seed in PROTOCOL["seeds"]:
                        run_one(config("DLinear", d, L, seed, lr, "control"), args, source, data_dir, hardware)
    finally:
        complete = report(args.output)
    raise SystemExit(0 if complete else 2)


if __name__ == "__main__":
    main()
