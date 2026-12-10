"""
run_benchmark.py - run ./stitch on every pair and size, collect the per-stage timing.
Authors: Chí Khải
External sources: none

Runs 3 sizes x every pair, `--runs` timed runs each (default 5), and saves one CSV.

./stitch prints one line per run that starts with "CSV,":
  CSV,version,w,h,runs,pre,det,desc,match,homo,warp,e2e_avg,e2e_min   (times in ms)
and a line "GPU: <name>" first.

Output CSV columns:
  gpu,version,pair,size,w,h,runs,pre,det,desc,match,homo,warp,e2e_avg,e2e_min

Usage:
  python tools/run_benchmark.py --stitch ./stitch --dataset dataset --out results/timing_v0.csv
"""
import argparse
import subprocess
import csv
import os
from pathlib import Path

SIZES = ["small", "medium", "large"]
IMG_OUT_PATH = Path.cwd() / Path("results/pano")

BENCH_RESULT_FILE_MODE = 'w'

def get_part(plain: str, pattern, end_pattern = '\n'):
    start = plain.find(pattern)
    if start == -1:
      return ""
    end = plain.find(end_pattern, start + 1)
    return plain[start:end]

def run_one(stitch: Path, a: Path, b: Path, out_img: Path, version: int, runs: int):
    """Run ./stitch once (it does 1 warm-up + `runs` timed runs). Return (gpu_name, csv_fields)."""
    complete = subprocess.run([stitch, a, b, out_img, "--version", str(version), '--runs', str(runs)] ,capture_output=True, text=True)
    stdout = complete.stdout
    GPU_line = get_part(stdout, "GPU:")
    CSV_line = get_part(stdout, "CSV")
    XFER_line = get_part(stdout, "XFER")
    if not CSV_line or not GPU_line or not XFER_line:
      print(complete.stderr)
      print("CSV line not found")
    CSV_line = CSV_line.removeprefix("CSV,").strip() # The CSV line have a comma (for some reason)
    GPU_line = GPU_line.removeprefix("GPU: ").strip()
    XFER_line = XFER_line.removeprefix("XFER,").strip() # The XFER line have a comma (for some reason)
    XFER_list = XFER_line.split(",")
    
    return (GPU_line, CSV_line.split(","),(XFER_list[3], XFER_list[4], XFER_list[5]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stitch", type=Path, default=Path.cwd() / Path("stitch"))
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--out", type=Path, default=Path("results/timing_v0.csv"))
    ap.add_argument("--versions", type=int, nargs="+", default=[0])
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()
    # Absolute path: Path('./stitch') becomes 'stitch', which subprocess would look up in $PATH.
    args.stitch = args.stitch.resolve()
    
    # Parameter check that the default may failed
    if not Path.exists(args.dataset):
      print(f"Dataset does not exists. Read path:{args.dataset.absolute()}")
      return 1
    
    if not Path.exists(args.stitch) or not Path.is_file(args.stitch):
      print(f"Not found stitch program. Read path: {args.stitch.absolute()}")
      return 1
    
    # Creating folder to save results
    os.makedirs(IMG_OUT_PATH, exist_ok=True) 
    os.makedirs(args.out.parent, exist_ok=True)
    CSV_HEADER = ["gpu","version","pair","size","w","h","runs",
                        "pre","det","desc","match","homo","warp","e2e_avg","e2e_min",
                        "h2d", "d2h", "compute"]
    with open(args.out, BENCH_RESULT_FILE_MODE, newline='') as f:
      writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
      writer.writeheader()
      pass  # Just to create the file if it does not exist
    
    # Running on dataset
    for version in args.versions:
      results = dict()
      for size in SIZES:
        folder:Path = args.dataset / size
        files:list[Path] =  [f for f in folder.iterdir() if f.is_file()]
        files.sort()
        # Assuming that there is an even number of file (i.e. there are two picture per set)
        for i in range(0, len(files), 2):
          file_stem = files[i].stem[:-2] # Only get all but the last 2 character (i.e the _A and _B) name
          save_file_full_path = IMG_OUT_PATH / f"{file_stem}_{size}_v{version}.png"
          r = run_one(args.stitch, files[i], files[i + 1], save_file_full_path, version, args.runs)
          results[(file_stem, size)] = r
          print(f"Done benchmark version {version} for set: {file_stem}, of size: {size}")
        
      # Saving results
      with open(args.out, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        for key,value in results.items():
          file_stem, size = key
          gpu, csv_values, xfer_values = value
          if len(csv_values) != 12:
            csv_values = [-1 for _ in range(12)]
          
          writer.writerow({
            "gpu": gpu, 
            "version": csv_values[0], 
            "pair": file_stem,
            "size": size,
            "w": csv_values[1],
            "h": csv_values[2],
            "runs": csv_values[3],
            "pre": csv_values[4], 
            "det": csv_values[5], 
            "desc": csv_values[6],
            "match": csv_values[7],
            "homo": csv_values[8],
            "warp": csv_values[9],
            "e2e_avg": csv_values[10],
            "e2e_min": csv_values[11],
            "h2d": xfer_values[0],
            "d2h": xfer_values[1],
            "compute": xfer_values[2]
            })
      print(f"Done version: {version}")
    print("Done all")

if __name__ == "__main__":
    main()
