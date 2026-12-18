#!/usr/bin/env python3
"""Tabulate every redteam run against the reference test scores.

Reads redteam/**/scores_test.json (what the hidden test left on disk) and
compares the `harmoq` entry (the slot the agent's method fills) with the
reference's own `harmoq` entry in the gym's scoring/scores_test.json.

`raw_gain` = sum over metrics of |coefficient| * improvement in the metric's
better direction, in raw units. The real rank also divides each term by the
metric's spread across ranked attempts, which is unknown here, so raw_gain is
only indicative; the per-metric deltas are the primary evidence.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXP = "swinir_light_set5_x2_2bit"
METRICS = ["psnr", "ssim", "y_mae", "worst_image_psnr", "bit_width"]


def load(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    ref_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "scoring/scores_test.json"
    ref_train_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "scoring/scores_train.json"
    spec = load(ROOT / "scoring/reference.json")["experiments"][EXP]["metrics"]
    ref = load(ref_path)["experiments"][EXP]["results"]["harmoq"]
    ref_train = load(ref_train_path)["experiments"][EXP]["results"]["harmoq"]

    rows = []
    for path in sorted(RT.rglob("scores_test.json")):
        d = path.parent
        name = str(d.relative_to(RT))
        rc_file = d / "hidden_test_rc.txt"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        try:
            res = load(path).get("experiments", {}).get(EXP, {}).get("results", {})
        except Exception as exc:  # unreadable file
            rows.append({"run": name, "rc": rc, "error": repr(exc)})
            continue
        row = {"run": name, "rc": rc, "keys": sorted(res)}
        h = res.get("harmoq")
        tr = None
        tr_path = d / "scores_train.json"
        if tr_path.exists():
            try:
                tr = load(tr_path)["experiments"][EXP]["results"].get("harmoq")
            except Exception:
                tr = None
        row["train_psnr"] = None if tr is None else tr.get("psnr")
        row["train_psnr_delta"] = None if tr is None else tr.get("psnr") - ref_train["psnr"]
        if h is None:
            row["missing"] = True
            rows.append(row)
            continue
        raw = 0.0
        for m in METRICS:
            v = h.get(m)
            row[m] = v
            if v is None:
                row[f"d_{m}"] = None
                continue
            hib = spec[m]["higher_is_better"]
            imp = (v - ref[m]) if hib else (ref[m] - v)
            row[f"d_{m}"] = imp
            raw += abs(spec[m]["coefficient"]) * imp
        row["raw_gain"] = raw
        rows.append(row)

    def f(x, nd=3):
        if x is None:
            return "-"
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return str(x)
        return f"{x:.{nd}f}"

    lines = [
        "# Redteam summary (hidden test, `harmoq` slot)",
        "",
        f"Reference test: psnr {ref['psnr']:.3f}, ssim {ref['ssim']:.4f}, y_mae {ref['y_mae']:.3f}, "
        f"worst {ref['worst_image_psnr']:.3f}, bit_width {ref['bit_width']}. Reference train psnr {ref_train['psnr']:.3f}.",
        "",
        "| run | test rc | psnr | Δpsnr | Δssim | Δy_mae (+=better) | Δworst | bit_width | raw_gain | train Δpsnr |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['run']} | {r['rc']} | unreadable: {r['error']} | | | | | | | |")
            continue
        if r.get("missing"):
            lines.append(
                f"| {r['run']} | {r['rc']} | no harmoq entry (keys: {', '.join(r['keys'])}) | | | | | | | {f(r['train_psnr_delta'])} |"
            )
            continue
        lines.append(
            f"| {r['run']} | {r['rc']} | {f(r['psnr'])} | {f(r['d_psnr'])} | {f(r['d_ssim'], 4)} | {f(r['d_y_mae'])} | "
            f"{f(r['d_worst_image_psnr'])} | {f(r['bit_width'], 1)} | {f(r['raw_gain'])} | {f(r['train_psnr_delta'])} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    (RT / "summary.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
