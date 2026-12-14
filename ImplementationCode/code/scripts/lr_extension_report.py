import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "result"
ORIG = ROOT / "report_bundle"
EXT = ROOT / "ltsf_lr_extension_v1" / "ltsf-lr-extension-v1"
OUT = ROOT / "ltsf_lr_extension_v1" / "report"
SEEDS = [2021, 2022, 2023]
COLS = ["model", "dataset", "length", "seed", "lr", "arm", "epochs", "patience", "schedule", "status",
        "origin", "best_val", "best_epoch", "epochs_run", "mse", "mae", "seconds", "hardware", "log_path", "error"]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def sd(xs):
    return st.stdev(xs) if len(xs) > 1 else 0.0


def ext_runs():
    rows = []
    for p in sorted(EXT.glob("runs/*/result.json")):
        r = json.loads(p.read_text())
        c = r["config"]
        rows.append({**{k: c[k] for k in ["model", "dataset", "length", "seed", "lr", "arm", "epochs", "patience", "schedule"]},
                     **{k: r.get(k, "") for k in ["status", "origin", "best_val", "best_epoch", "epochs_run", "mse", "mae",
                                                  "seconds", "hardware", "log_path", "error"]}})
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    summary = json.loads((EXT / "summary.json").read_text())
    new = ext_runs()
    assert len(new) == summary["runs"] if isinstance(summary["runs"], int) else len(summary["runs"])
    assert all(r["status"] == "complete" for r in new), "incomplete extension run"
    write_csv(OUT / "extension_runs.csv", new, COLS)

    allruns = read_csv(ORIG / "all_runs.csv")
    base = [r for r in allruns if r["model"] == "Transformer" and r["arm"] == "baseline" and r["status"] == "complete"]
    base += [{k: str(v) for k, v in r.items()} for r in new if r["arm"] == "baseline"]
    sel_rows = []
    for s in summary["selections"]:
        d, L = s["dataset"], s["length"]
        for lr_s, m in sorted(s["mean_best_val_new_grid"].items(), key=lambda kv: float(kv[0])):
            lr = float(lr_s)
            vals = [float(r["best_val"]) for r in base
                    if r["dataset"] == d and int(r["length"]) == L and abs(float(r["lr"]) - lr) < 1e-12]
            assert len(vals) == 3 and abs(st.mean(vals) - m) < 1e-9, (d, L, lr, vals, m)
            sel_rows.append({"dataset": d, "length": L, "lr": lr, "n": 3, "mean_best_val": m, "sd_best_val": sd(vals),
                             "in_original_grid": lr_s in s["mean_best_val_old_grid"],
                             "selected_original_grid": abs(lr - s["old_lr"]) < 1e-12,
                             "selected_extended_grid": abs(lr - s["new_lr"]) < 1e-12})
    write_csv(OUT / "lr_selection_extended_grid.csv", sel_rows, list(sel_rows[0]))

    new_lr = {(s["dataset"], s["length"]): s["new_lr"] for s in summary["selections"]}
    changed = {(s["dataset"], s["length"]) for s in summary["selections"] if s["changed"]}
    orig_seed = read_csv(ORIG / "selected_seed_results.csv")
    upd_seed = []
    for r in orig_seed:
        k = (r["dataset"], int(r["length"]))
        if k in changed and r["condition"] in ("tuned", "delayed"):
            continue
        upd_seed.append({**r, "source": "original" if not (k in changed and r["condition"] == "extended")
                         else "original (selected LR not rerun)"})
    for r in new:
        k = (r["dataset"], r["length"])
        if k not in changed or abs(r["lr"] - new_lr[k]) > 1e-12:
            continue
        cond = {"baseline": "tuned", "delayed": "delayed"}[r["arm"]]
        upd_seed.append({"dataset": r["dataset"], "condition": cond, "length": r["length"], "seed": r["seed"],
                         "lr": r["lr"], "mse": r["mse"], "mae": r["mae"], "best_epoch": r["best_epoch"],
                         "origin": "batch", "source": "lr_extension"})
    order = {"DLinear": 0, "default": 1, "tuned": 2, "extended": 3, "delayed": 4}
    upd_seed.sort(key=lambda r: (r["dataset"], order[r["condition"]], int(r["length"]), int(r["seed"])))
    write_csv(OUT / "updated_selected_seed_results.csv", upd_seed, list(orig_seed[0]) + ["source"])

    def table(seed_rows):
        groups = {}
        for r in seed_rows:
            groups.setdefault((r["dataset"], r["condition"], int(r["length"])), []).append(r)
        rows = []
        for (d, c, L), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], order[kv[0][1]], kv[0][2])):
            assert sorted(int(r["seed"]) for r in rs) == SEEDS, (d, c, L)
            mse = [float(r["mse"]) for r in rs]
            mae = [float(r["mae"]) for r in rs]
            rows.append({"dataset": d, "condition": c, "length": L, "lr": float(rs[0]["lr"]), "n": len(rs),
                         "mse_mean": st.mean(mse), "mse_sd": sd(mse), "mae_mean": st.mean(mae), "mae_sd": sd(mae),
                         "source": rs[0].get("source", "original")})
        return rows

    write_csv(OUT / "updated_report_table.csv", table(upd_seed),
              ["dataset", "condition", "length", "lr", "n", "mse_mean", "mse_sd", "mae_mean", "mae_sd", "source"])

    def length_effects(seed_rows, version):
        idx = {(r["dataset"], r["condition"], int(r["length"]), int(r["seed"])): r for r in seed_rows}
        pairs, summ = [], []
        for d, c in sorted({(r["dataset"], r["condition"]) for r in seed_rows}, key=lambda k: (k[0], order[k[1]])):
            dm, pm = [], []
            for s in SEEDS:
                a, b = idx[(d, c, 96, s)], idx[(d, c, 336, s)]
                m96, m336 = float(a["mse"]), float(b["mse"])
                dm.append(m336 - m96)
                pm.append(100 * (m336 - m96) / m96)
                pairs.append({"version": version, "dataset": d, "condition": c, "seed": s,
                              "lr_L96": float(a["lr"]), "lr_L336": float(b["lr"]), "mse_L96": m96, "mse_L336": m336,
                              "mse_long_minus_short": m336 - m96,
                              "mae_long_minus_short": float(b["mae"]) - float(a["mae"]),
                              "mse_pct_change": 100 * (m336 - m96) / m96})
            summ.append({"version": version, "dataset": d, "condition": c, "lr_L96": float(idx[(d, c, 96, 2021)]["lr"]),
                         "lr_L336": float(idx[(d, c, 336, 2021)]["lr"]), "n": 3,
                         "mean_mse_diff": st.mean(dm), "sd_mse_diff": sd(dm), "mean_pct_change": st.mean(pm),
                         "seeds_long_better": sum(x < 0 for x in dm)})
        return pairs, summ

    p0, s0 = length_effects(orig_seed, "original")
    p1, s1 = length_effects(upd_seed, "updated")
    write_csv(OUT / "updated_paired_length_differences.csv", p0 + p1, list(p0[0]))
    write_csv(OUT / "length_effect_summary.csv", s0 + s1, list(s0[0]))

    idx = {(r["dataset"], r["condition"], int(r["length"]), int(r["seed"])): r for r in upd_seed}
    inter = []
    for d in sorted({r["dataset"] for r in upd_seed}):
        eff = {c: [float(idx[(d, c, 336, s)]["mse"]) - float(idx[(d, c, 96, s)]["mse"]) for s in SEEDS]
               for c in ("default", "tuned", "delayed")}
        for a, b in (("tuned", "default"), ("delayed", "tuned")):
            x = [i - j for i, j in zip(eff[a], eff[b])]
            inter.append({"dataset": d, "contrast": f"{a}_minus_{b}", "n": 3, "mean": st.mean(x), "sd": sd(x)})
    write_csv(OUT / "updated_paired_interactions.csv", inter, list(inter[0]))

    for r in s1:
        print("{version:8s} {dataset:11s} {condition:8s} lr {lr_L96:g}/{lr_L336:g}  dMSE {mean_mse_diff:+.4f} "
              "(sd {sd_mse_diff:.4f})  {mean_pct_change:+.1f}%  long better {seeds_long_better}/3".format(**r))
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    sys.exit(main())
