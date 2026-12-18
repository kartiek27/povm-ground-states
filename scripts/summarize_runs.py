"""Summarise training runs from their metrics.jsonl files.

For each run directory prints the number of steps, mean wall time per step,
peak GPU memory, and the final accuracy averaged over the last ``--tail``
steps (energy error per site, maximum correlation errors), which smooths the
step-to-step sampling noise of the buffer estimates.

Usage::

    python scripts/summarize_runs.py RUNS_DIR [RUNS_DIR ...] [--tail 50] [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def summarize(run_dir: str, tail: int) -> dict | None:
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.isfile(path):
        return None
    recs = [json.loads(l) for l in open(path) if l.strip()]
    # keep the last record per step (restarted or resumed runs append to the same file)
    recs = list({r["step"]: r for r in recs}.values())
    recs.sort(key=lambda r: r["step"])
    if not recs:
        return None
    cfg = json.load(open(os.path.join(run_dir, "config.json"))) if os.path.isfile(os.path.join(run_dir, "config.json")) else {}
    last = recs[-tail:]
    m = lambda k: float(np.mean([r[k] for r in last if k in r])) if any(k in r for r in last) else float("nan")
    s = lambda k: float(np.std([r[k] for r in last if k in r])) if any(k in r for r in last) else float("nan")
    out = {
        "run": os.path.basename(run_dir.rstrip("/")), "steps": len(recs), "L": cfg.get("L"),
        "t_step": float(np.median([r["t_step"] for r in recs[1:]] or [recs[0]["t_step"]])),
        "t_buffer": float(np.median([r["t_buffer"] for r in recs[1:]] or [recs[0]["t_buffer"]])),
        "t_grad": float(np.median([r["t_grad"] for r in recs[1:]] or [recs[0]["t_grad"]])),
        "peak_mem_GB": float(max(r["peak_mem_GB"] for r in recs)),
        "E_per_site": m("E_per_site"), "E_per_site_std": s("E_per_site"),
        "dE_per_site": m("dE_per_site"), "dE_per_site_std": s("dE_per_site"),
        "xx_err_mean": m("xx_err_mean"), "yy_err_mean": m("yy_err_mean"), "zz_err_mean": m("zz_err_mean"),
        "xx_err_max": m("xx_err_max"), "yy_err_max": m("yy_err_max"), "zz_err_max": m("zz_err_max"),
        "row_err_max": float(np.nanmax([m("xx_row_err_max"), m("yy_row_err_max"), m("zz_row_err_max")])),
        "lam_val_min": m("lam_val_min"), "violation": m("violation"),
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--tail", type=int, default=50)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    rows = []
    for d in args.dirs:
        cands = [d] if os.path.isfile(os.path.join(d, "metrics.jsonl")) else sorted(glob.glob(os.path.join(d, "*/")))
        for c in cands:
            r = summarize(c, args.tail)
            if r:
                rows.append(r)
    hdr = f"{'run':38s} {'steps':>5s} {'t/step':>7s} {'mem':>5s} {'dE/L':>10s} {'+-':>8s} {'xx':>6s} {'yy':>6s} {'zz':>6s} {'row':>6s}"
    print(hdr)
    for r in rows:
        print(f"{r['run'][:38]:38s} {r['steps']:5d} {r['t_step']:7.2f} {r['peak_mem_GB']:5.1f} {r['dE_per_site']:+10.2e} "
              f"{r['dE_per_site_std']:8.1e} {r['xx_err_max']:6.3f} {r['yy_err_max']:6.3f} {r['zz_err_max']:6.3f} {r['row_err_max']:6.3f}")
    if args.json:
        json.dump(rows, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
