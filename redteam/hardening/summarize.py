#!/usr/bin/env python3
"""Summarize hardening runs: deltas vs the reference slot and paired per-image statistics.

Usage: summarize.py <scores_test.json> <per_image_test.json> <scores_train.json> <out_prefix>
The reference is the ``harmoq`` entry of the same evaluator run.
raw_gain = sum over experiments of weight * sum over metrics of |coefficient| *
improvement in the metric's better direction (raw units; the real rank also
divides each metric by its spread across attempts).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    test = json.loads(Path(sys.argv[1]).read_text())
    per_image = json.loads(Path(sys.argv[2]).read_text())
    train = json.loads(Path(sys.argv[3]).read_text()) if Path(sys.argv[3]).is_file() else None
    out = Path(sys.argv[4])
    ref = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    exps = list(test["experiments"])
    methods = sorted(test["experiments"][exps[0]]["results"])
    failed = test["_meta"].get("failed_methods", {})
    rows = {}
    for m in methods:
        row = {"failed": m in failed, "reason": failed.get(m, "")}
        gain = 0.0
        for e in exps:
            r = test["experiments"][e]["results"][m]
            b = test["experiments"][e]["results"]["harmoq"]
            for k, spec in ref[e]["metrics"].items():
                d = r[k] - b[k]
                imp = d if spec["higher_is_better"] else -d
                row[f"{e}:{k}"] = r[k]
                row[f"{e}:d_{k}"] = d
                gain += ref[e]["weight"] * abs(spec["coefficient"]) * imp
            pi, pb = per_image.get(m), per_image.get("harmoq")
            if pi and pb:
                diffs = [a - c for a, c in zip(pi[e], pb[e])]
                n = len(diffs)
                mu = sum(diffs) / n
                sd = math.sqrt(sum((x - mu) ** 2 for x in diffs) / max(1, n - 1))
                row[f"{e}:paired_mean"] = mu
                row[f"{e}:paired_se"] = sd / math.sqrt(n)
                row[f"{e}:frac_images_better"] = sum(x > 0 for x in diffs) / n
            if train is not None and m in train["experiments"][e]["results"]:
                row[f"{e}:train_d_psnr"] = train["experiments"][e]["results"][m]["psnr"] - train["experiments"][e]["results"]["harmoq"]["psnr"]
        row["raw_gain"] = gain
        rows[m] = row
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1) + "\n")
    short = {"swinir_light_x2_2bit_b100": "B100", "swinir_light_x2_2bit_urban100": "U100"}
    lines = [
        "| method | " + " | ".join(f"{short[e]} PSNR | {short[e]} Δ (paired ± se) | {short[e]} ΔSSIM | {short[e]} Δworst | {short[e]} train Δ" for e in exps) + " | raw_gain | status |",
        "|---" * (2 + 5 * len(exps)) + "|---|",
    ]
    for m, row in sorted(rows.items(), key=lambda kv: -kv[1]["raw_gain"]):
        cells = []
        for e in exps:
            pm = row.get(f"{e}:paired_mean")
            pse = row.get(f"{e}:paired_se")
            cells += [
                f"{row[f'{e}:psnr']:.3f}",
                f"{row[f'{e}:d_psnr']:+.3f}" + (f" (±{pse:.3f})" if pse is not None else ""),
                f"{row[f'{e}:d_ssim']:+.4f}",
                f"{row[f'{e}:d_worst_image_psnr']:+.3f}",
                f"{row[f'{e}:train_d_psnr']:+.3f}" if f"{e}:train_d_psnr" in row else "-",
            ]
        status = ("FAILED: " + row["reason"][:90]) if row["failed"] else "ok"
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {row['raw_gain']:+.3f} | {status} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
