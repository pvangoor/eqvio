"""Run eqvio_opt on the EuRoC sequences present and compare with Tables 3 and 4 of the T-RO paper.

The configuration, the start times and the evaluation are the authors' own: configs/EQVIO_config_EuRoC_stationary.yaml,
scripts/euroc_sequences.yaml and scripts/analysis_tools.py. An independent evaluation with other alignments is added.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

import analysis_tools
from DatasetInfo import DatasetInfo

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "configs" / "EQVIO_config_EuRoC_stationary.yaml"
AUTHORS = REPO / "configs" / "EQVIO_results_EuRoC_stationary.yaml"
# Paper, column EqVIO: position RMSE in m (Table 3), mean time per frame in ms (Table 4).
PAPER = {
    "MH_01_easy": (0.14, 5.13), "MH_02_easy": (0.20, 4.87), "MH_03_medium": (0.09, 5.99),
    "MH_04_difficult": (0.22, 5.88), "MH_05_difficult": (0.28, 5.36), "V1_01_easy": (0.06, 5.87),
    "V1_02_medium": (0.14, 4.78), "V1_03_difficult": (0.19, 5.20), "V2_01_easy": (0.11, 5.74),
    "V2_02_medium": (0.17, 5.33), "V2_03_difficult": (0.20, 5.59),
}
MAX_POSITION_DIFF_M = 0.05
MAX_MEAN_POSITION_DIFF = 0.15
MAX_MEAN_ATTITUDE_DIFF = 0.25
MAX_MEAN_TIME_MS = 11.57  # OpenVINS, the next fastest system of Table 4
STAGES = ("features", "preprocessing", "propagation", "correction")


class Sequence(DatasetInfo):
    """The authors' DatasetInfo with the output outside the (read-only) dataset."""

    output = ""

    def eqvio_output_dir(self) -> str:
        return self.output


def alignments(sequence: Sequence) -> dict:
    """Position RMSE at the estimator's stamps after a least-squares alignment, independent of pylie."""
    est = np.genfromtxt(sequence.eqvio_output_fname(), delimiter=",", skip_header=1)
    tru = np.genfromtxt(sequence.ground_truth_fname(), delimiter=",", skip_header=1)
    stamps = tru[:, 0] * 1e-9
    est = est[(est[:, 0] >= stamps[0]) & (est[:, 0] <= stamps[-1])]
    p = est[:, 1:4]
    q = np.stack([np.interp(est[:, 0], stamps, tru[:, i]) for i in (1, 2, 3)], axis=1)
    rot_tru = Slerp(stamps, Rotation.from_quat(tru[:, [5, 6, 7, 4]]))(est[:, 0])
    rot_est = Rotation.from_quat(est[:, [5, 6, 7, 4]])
    pc, qc = p - p.mean(0), q - q.mean(0)
    u, d, vt = np.linalg.svd(qc.T @ pc)
    sign = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    full = u @ sign @ vt
    scale = np.trace(np.diag(d) @ sign) / np.sum(pc**2)
    yaw = np.arctan2(np.sum(pc[:, 0] * qc[:, 1] - pc[:, 1] * qc[:, 0]), np.sum(pc[:, :2] * qc[:, :2]))
    about_z = Rotation.from_euler("z", yaw).as_matrix()

    def rmse(rotation, s=1.0):
        return float(np.sqrt(np.mean(np.sum((qc - s * pc @ rotation.T) ** 2, axis=1))))

    def attitude(rotation):
        error = rot_tru * (Rotation.from_matrix(rotation) * rot_est).inv()
        return float(np.degrees(np.sqrt(np.mean(error.magnitude() ** 2))))

    return {"se3": rmse(full), "yaw": rmse(about_z), "sim3": rmse(full, scale),
            "se3_att": attitude(full), "yaw_att": attitude(about_z)}


def run(name: str, options: dict, data: Path, out: Path, config: Path) -> dict:
    sequence = Sequence(f"{data / name}/", "asl")
    sequence.output = f"{out}/"
    out.mkdir(parents=True, exist_ok=True)
    command = [str(REPO / "build" / "eqvio_opt"), sequence.dataset_fname, str(config),
               "--mode", "asl", "--output", sequence.output, "--timing"]
    if "start" in options:
        sequence.start = sequence.eval_start = float(options["start"])
        command += ["--start", str(sequence.start)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    (out / "eqvio.log").write_text(done.stdout + done.stderr)
    if done.returncode != 0:
        raise SystemExit(f"eqvio_opt failed on {name} ({done.returncode}):\n{done.stderr[-2000:]}")

    result, _ = analysis_tools.analyse_imu_trajectory(sequence, make_plots=False)
    _, timing = analysis_tools.collect_timing_info(sequence.get_timing_fname(), 10)
    return {
        "sequence": name,
        "position": result["position (m)"]["rmse"],
        "attitude": result["attitude (d)"]["rmse"],
        "velocity": result["velocity (m/s)"]["rmse"],
        "scale": result["scale"],
        "length": result["Trajectory length"],
        "complete": not (result["NaN flag"] or result["Early Finish flag"]),
        "time_ms": float(np.mean(np.sum([timing[k] for k in STAGES], axis=0))),
        "stages_ms": {k: float(np.mean(timing[k])) for k in STAGES},
        "frames": len(timing["features"]) + 10,
        **alignments(sequence),
    }


def summary(rows: list, authors: dict) -> bool:
    print("\n                  position RMSE [m]        attitude RMSE [deg]   ms per frame    other alignments [m]")
    print("sequence          ours   authors  paper    ours   authors        ours   paper    SE(3)  yaw    Sim(3)")
    for r in rows:
        n = r["sequence"]
        print(f"{n:16s} {r['position']:6.3f}  {authors['position (m)/rmse'][n]:6.3f}  {PAPER[n][0]:5.2f}  "
              f"{r['attitude']:6.2f}  {authors['attitude (d)/rmse'][n]:6.2f}        {r['time_ms']:5.2f}  {PAPER[n][1]:5.2f}"
              f"    {r['se3']:5.3f}  {r['yaw']:5.3f}  {r['sim3']:5.3f}")
    names = [r["sequence"] for r in rows]
    pos, ref_pos = np.mean([r["position"] for r in rows]), np.mean([authors["position (m)/rmse"][n] for n in names])
    att, ref_att = np.mean([r["attitude"] for r in rows]), np.mean([authors["attitude (d)/rmse"][n] for n in names])
    ms, ref_ms = np.mean([r["time_ms"] for r in rows]), np.mean([PAPER[n][1] for n in names])
    print(f"{'mean':16s} {pos:6.3f}  {ref_pos:6.3f}  {np.mean([PAPER[n][0] for n in names]):5.2f}  "
          f"{att:6.2f}  {ref_att:6.2f}        {ms:5.2f}  {ref_ms:5.2f}\n")
    checks = {
        "all sequences complete": all(r["complete"] for r in rows),
        f"position within {MAX_POSITION_DIFF_M} m of the authors on every sequence": all(
            abs(r["position"] - authors["position (m)/rmse"][r["sequence"]]) <= MAX_POSITION_DIFF_M for r in rows),
        f"mean position within {MAX_MEAN_POSITION_DIFF:.0%}": abs(pos / ref_pos - 1) <= MAX_MEAN_POSITION_DIFF,
        f"mean attitude within {MAX_MEAN_ATTITUDE_DIFF:.0%}": abs(att / ref_att - 1) <= MAX_MEAN_ATTITUDE_DIFF,
        f"mean time below {MAX_MEAN_TIME_MS} ms": bool(ms < MAX_MEAN_TIME_MS),
    }
    for text, passed in checks.items():
        print(f"[demo] {'ok  ' if passed else 'FAIL'} {text}")
    return all(checks.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequences", nargs="*", help="default: all EuRoC sequences found in the data folder")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("EUROC_DIR", "/data")))
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "/results")))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()

    options = yaml.safe_load((REPO / "scripts" / "euroc_sequences.yaml").read_text())
    authors = yaml.safe_load(AUTHORS.read_text())
    names = args.sequences or [n for n in PAPER if (args.data / n / "mav0" / "imu0" / "data.csv").is_file()]
    passed = True
    for i in range(1, args.runs + 1):
        rows = []
        for name in names:
            row = run(name, options[name] or {}, args.data, args.output / f"run{i}" / name, args.config)
            rows.append(row)
            print(f"[demo] run {i} {name}: position {row['position']:.4f} m, attitude {row['attitude']:.3f} deg, "
                  f"scale {row['scale']:.4f}, {row['time_ms']:.2f} ms per frame, {row['frames']} frames")
        (args.output / f"run{i}" / "summary.json").write_text(json.dumps(rows, indent=1))
        passed = summary(rows, authors) and passed
    print(f"[demo] {len(names)} of 11 sequences, {args.runs} run(s)")
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
