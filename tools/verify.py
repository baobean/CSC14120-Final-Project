"""
verify.py - check that a GPU version gives the same results as V0 (spec: "Every version must
produce results consistent with V0"). Run it before every tag.

Authors: DHDH (baseline by NDB)
External sources: none

For each pair and size it runs V0 and the version once (--runs 1), then compares:
  - the counts line: keypoints A/B, described A/B, matches, inliers
  - H: where the 4 corners of B land with V0's H vs the version's H (max distance, pixels)
  - the panorama: same size? max and mean absolute difference of the pixel values
V0 results are cached in results/verify/ (V0 is slow at the large size); --fresh re-runs V0.

PASS rules (EMERGENCY_PLAN.md section 6):
  counts: keypoints and described equal; matches and inliers within 1 %
  H corners: < 1.0 px
  panorama: same size and mean |diff| < 1.0 (0..255 scale)

Usage:
  python tools/verify.py --version 1                       # all pairs, all sizes
  python tools/verify.py --version 2 --sizes small         # quick check while coding
  python tools/verify.py --version 4 --out results/verify_v4.csv

Exit code 1 if any case fails, so it can guard a tag:  python tools/verify.py --version 3 && git tag v3
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SIZES = ["small", "medium", "large"]
COUNT_KEYS = ["kpA", "kpB", "descA", "descB", "matches", "inliers"]
COUNTS_RE = re.compile(r"counts: keypoints A=(\d+) B=(\d+) \| described A=(\d+) B=(\d+) \| "
                       r"matches=(\d+) \| inliers=(\d+)")


def run(stitch, a, b, out_png, version):
    """Run ./stitch once. Return (counts dict, H as 3x3 array)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(stitch), str(a), str(b), str(out_png), "--version", str(version),
                        "--runs", "1"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"V{version} failed on {a.name}:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
    return parse(r.stdout)


def parse(log):
    m = COUNTS_RE.search(log)
    if not m:
        raise RuntimeError("no counts line in the output:\n" + log[-800:])
    counts = dict(zip(COUNT_KEYS, map(int, m.groups())))
    h_line = next(l for l in log.splitlines() if l.startswith("H,"))
    H = np.array([float(v) for v in h_line.split(",")[1:]]).reshape(3, 3)
    return counts, H


def corner_error(H0, H1, w, h):
    """Max distance (px) between the 4 corners of B mapped by H0 and by H1."""
    pts = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], dtype=float).T
    p0, p1 = H0 @ pts, H1 @ pts
    p0, p1 = p0[:2] / p0[2], p1[:2] / p1[2]
    return float(np.max(np.linalg.norm(p0 - p1, axis=0)))


def image_diff(png0, png1):
    a = np.asarray(Image.open(png0).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(png1).convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        return False, float("nan"), float("nan")
    d = np.abs(a - b)
    return True, float(d.max()), float(d.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--stitch", type=Path, default=Path("stitch"))
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--sizes", nargs="+", default=SIZES)
    ap.add_argument("--pairs", nargs="*", help="default: every <pair>_A.png in dataset/small")
    ap.add_argument("--out", type=Path, help="CSV of the results (for the notebook)")
    ap.add_argument("--fresh", action="store_true", help="re-run V0 instead of using the cache")
    args = ap.parse_args()
    stitch = args.stitch.resolve()  # Path('./stitch') would be looked up in $PATH
    work = Path("results/verify")

    pairs = args.pairs or sorted((p.name[:-len("_A.png")] for p in (args.dataset / "small").glob("*_A.png")),
                                 key=lambda n: (n == "challenging", n))
    rows, all_ok = [], True
    for size in args.sizes:
        for pair in pairs:
            a = args.dataset / size / f"{pair}_A.png"
            b = args.dataset / size / f"{pair}_B.png"
            png0, log0 = work / f"v0_{pair}_{size}.png", work / f"v0_{pair}_{size}.txt"
            if args.fresh or not (png0.exists() and log0.exists()):
                c0, H0 = run(stitch, a, b, png0, 0)
                log0.write_text(",".join(str(c0[k]) for k in COUNT_KEYS) + "\n" +
                                ",".join(f"{v:.10g}" for v in H0.ravel()) + "\n")
            else:
                lines = log0.read_text().splitlines()
                c0 = dict(zip(COUNT_KEYS, map(int, lines[0].split(","))))
                H0 = np.array([float(v) for v in lines[1].split(",")]).reshape(3, 3)
            png1 = work / f"v{args.version}_{pair}_{size}.png"
            c1, H1 = run(stitch, a, b, png1, args.version)

            w, h = Image.open(a).size
            herr = corner_error(H0, H1, w, h)
            same_size, dmax, dmean = image_diff(png0, png1)
            counts_ok = all(c0[k] == c1[k] for k in ["kpA", "kpB", "descA", "descB"]) and \
                all(abs(c0[k] - c1[k]) <= 0.01 * max(c0[k], 1) for k in ["matches", "inliers"])
            ok = counts_ok and herr < 1.0 and same_size and dmean < 1.0
            all_ok &= ok
            row = {"version": args.version, "pair": pair, "size": size,
                   **{f"{k}_v0": c0[k] for k in COUNT_KEYS}, **{f"{k}_v": c1[k] for k in COUNT_KEYS},
                   "H_corner_err_px": round(herr, 4), "img_same_size": same_size,
                   "img_max_diff": dmax, "img_mean_diff": round(dmean, 4), "pass": ok}
            rows.append(row)
            diffs = " ".join(f"{k}={c1[k]}" + ("" if c1[k] == c0[k] else f"(V0 {c0[k]})") for k in COUNT_KEYS)
            print(f"{'PASS' if ok else 'FAIL'} V{args.version} {pair:12s} {size:6s} {diffs} | "
                  f"H corners {herr:.3f} px | image max {dmax:.0f} mean {dmean:.3f}", flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print("Wrote", args.out)
    print("ALL PASS" if all_ok else "SOME CASES FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
