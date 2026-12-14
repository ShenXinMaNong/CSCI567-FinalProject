#!/usr/bin/env python3
"""Follow-up to ltsf-final-v1: widen the Transformer LR grid outward by one value per dataset.

Reuses the frozen runner and the frozen source snapshot of the original study (both verified
by SHA-256 against its frozen_manifest.json), writes to a separate output directory, and never
touches the original results. Phase per dataset: baseline runs at the new LR (2 lengths x 3 seeds),
re-select the LR on validation over the 4-value grid, then run the delayed arm at the new LR only
for (dataset, length) pairs whose selection changed.
"""
import argparse
import importlib.util
import json
import statistics as st
import sys
import time
from pathlib import Path

NEW_LRS = {"ETTh1": 1e-5, "electricity": 1e-3}
SEEDS = [2021, 2022, 2023]
LENGTHS = [96, 336]


def load_runner(path, manifest):
    spec = importlib.util.spec_from_file_location("ltsf_final_batch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.digest(path) != manifest["hashes"]["batch_runner"]:
        raise SystemExit(f"Runner hash differs from the frozen manifest: {path}")
    return mod


def verify_snapshot(B, source, manifest):
    hashes = manifest["hashes"]
    py = {k: v for k, v in hashes.items() if k.endswith(".py")}
    for rel, h in py.items():
        if B.digest(source / rel) != h:
            raise SystemExit(f"Snapshot file changed: {rel}")
    data_dir = Path(manifest["dataset_directory"])
    for name in ["ETTh1", "electricity"]:
        if B.digest(data_dir / f"{name}.csv") != hashes[f"dataset/{name}.csv"]:
            raise SystemExit(f"Dataset changed: {name}.csv")
    return data_dir, len(py)


def records(*dirs):
    out = []
    for d in dirs:
        out += [json.loads(p.read_text()) for p in sorted((d / "runs").glob("*/result.json"))]
    return out


def select(recs, dataset, length):
    by_lr = {}
    for r in recs:
        c = r["config"]
        if (c["model"], c["dataset"], c["length"], c["arm"]) == ("Transformer", dataset, length, "baseline") \
                and r["status"] == "complete":
            by_lr.setdefault(c["lr"], []).append(r)
    table = {}
    for lr, rs in sorted(by_lr.items()):
        if sorted(r["config"]["seed"] for r in rs) != SEEDS:
            return None, {str(lr): "incomplete"}
        table[lr] = st.mean(r["best_val"] for r in rs)
    best = min((v, lr) for lr, v in table.items())[1]
    return best, {f"{lr:g}": v for lr, v in table.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--orig", type=Path, default=Path("/workspace/experiments/ltsf-final-v1"))
    p.add_argument("--output", type=Path, default=Path("/workspace/experiments/ltsf-lr-extension-v1"))
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--run-timeout-hours", type=float, default=4)
    args = p.parse_args()

    manifest = json.loads((args.orig / "frozen_manifest.json").read_text())
    B = load_runner(args.runner.resolve(), manifest)
    B.VERSION = "ltsf-lr-extension-v1"
    source = args.orig / "source_snapshot"
    data_dir, n_files = verify_snapshot(B, source, manifest)
    print(f"Verified runner, {n_files} snapshot files and 2 datasets against {args.orig}/frozen_manifest.json", flush=True)

    plan = [B.config("Transformer", d, L, s, lr, "baseline") for d, lr in NEW_LRS.items() for L in LENGTHS for s in SEEDS]
    if args.plan_only:
        for c in plan:
            print("PLAN", B.key(c))
        print("PLAN then: delayed arm at the new LR for any (dataset, length) whose validation selection changes")
        return

    import torch
    import numpy
    prop = torch.cuda.get_device_properties(0)
    if prop.total_memory / 1024 ** 3 < manifest["protocol"]["minimum_vram_gib"]:
        raise SystemExit("A 20 GB-class or larger GPU is required")
    hardware = f"{prop.name}; VRAM={prop.total_memory / 1024 ** 3:.2f} GiB"
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    B.dump(args.output / "sessions" / f"{time.time_ns()}.json", dict(
        utc=B.now(), hardware=hardware, python=sys.version, torch=torch.__version__,
        numpy=numpy.__version__, runner=str(args.runner.resolve()), source=str(source),
        new_lrs=NEW_LRS, based_on=str(args.orig)))

    summary = {"new_lrs": NEW_LRS, "selections": []}
    for d, lr in NEW_LRS.items():
        for c in [c for c in plan if c["dataset"] == d]:
            B.run_one(c, args, source, data_dir, hardware)
        for L in LENGTHS:
            old, old_tab = select(records(args.orig), d, L)
            new, new_tab = select(records(args.orig, args.output), d, L)
            changed = new is not None and new != old
            summary["selections"].append(dict(dataset=d, length=L, old_lr=old, new_lr=new, changed=changed,
                                              mean_best_val_old_grid=old_tab, mean_best_val_new_grid=new_tab))
            print(f"SELECT {d} L={L}: old grid -> {old:g}, extended grid -> {new if new is None else format(new, 'g')}"
                  f"{' (CHANGED)' if changed else ''}", flush=True)
            if changed:
                for s in SEEDS:
                    B.run_one(B.config("Transformer", d, L, s, new, "delayed"), args, source, data_dir, hardware)
        B.dump(args.output / "summary.json", summary)

    recs = records(args.output)
    summary["runs"] = [dict(key=B.key(r["config"]), status=r["status"], best_val=r.get("best_val"),
                            best_epoch=r.get("best_epoch"), epochs_run=r.get("epochs_run"),
                            mse=r.get("mse"), mae=r.get("mae"), seconds=r.get("seconds")) for r in recs]
    summary["failed"] = [x["key"] for x in summary["runs"] if x["status"] != "complete"]
    summary["finished_utc"] = B.now()
    B.dump(args.output / "summary.json", summary)
    Path("/workspace/DONE_lrext").write_text(B.now() + "\n")
    print(f"DONE: {len(recs)} runs, {len(summary['failed'])} failed -> {args.output}/summary.json", flush=True)


if __name__ == "__main__":
    main()
