---
venue: TRO
year: 2023
repo: pvangoor__eqvio
url: https://github.com/pvangoor/eqvio
commit: 3bcc01a
paper: "EqVIO: An Equivariant Filter for Visual-Inertial Odometry"
languages: C++, Python
ros: none (optional ROS 1 rosbag reader, not built)
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/run_euroc.py, docker/bag_to_asl.py, docker/check_simulation.py
base_image: ubuntu:22.04
gpu_required: "no"
data: "EuRoC MAV, 8 of 11 sequences (MH_01-05, V1_03, V2_01, V2_02) from local copies; robotics.ethz.ch did not answer, so V1_01, V1_02 and V2_03 are missing; UZH-FPV server did not answer either"
demo: "eqvio_opt on EuRoC with the authors' configuration, start times and evaluation scripts, compared with Tables 3 and 4; without data: 7 unit test programs and the built-in simulation"
run_command: "docker build -t eqvio . && docker run --rm --cpus=2 --memory=24g -e NVIDIA_VISIBLE_DEVICES=void -v <euroc>:/data:ro -v <results>:/results eqvio"
result: success
result_detail: "EuRoC, 8 of 11 sequences: position RMSE within 0.002 m of the authors' values on every sequence (mean 0.175 vs 0.176 m), attitude RMSE mean 1.85 vs 1.84 deg; trajectories identical in 5 runs; 6.8 ms per frame on two pinned cores (9.2-10.0 with only a CPU quota) vs 5.44 in the paper on another CPU; V1_01, V1_02, V2_03 and UZH-FPV not run (servers down)"
fixes: "submodules with ssh URLs cloned over https at the recorded commits; googletest pinned to v1.15.2 instead of main; EuRoC bags converted to the ASL format the authors used; authors' analysis functions called without their LaTeX plots; simulation started with 200 points instead of 5000"
image_size: 3.9 GB
build_minutes: 5
work_minutes: 55
date: "2026-12-30"
---

## Summary

Success on the part of the EuRoC experiment for which data was available. EqVIO is a monocular visual-inertial filter.
With the authors' configuration, start times and evaluation scripts, the position RMSE of all 8 sequences run agrees with
the authors' published values to about 2 mm or better, and the attitude RMSE to about 0.08 deg or better. The processing time is
of the same size as in the paper (6.8 ms against 5.44 ms per frame, on another CPU and a shared host).

Not covered: three EuRoC sequences (V1_01, V1_02, V2_03) and the UZH-FPV tables, because the dataset servers did not
answer, and the other algorithms of the tables (ROVIO, OpenVINS, VINS-Mono, MSCKF, OKVIS).

## Repository

- C++20 library and two programs: `eqvio_opt` (datasets: ASL, rosbag, UZH-FPV, ...) and `eqvio_sim` (simulation).
  Dependencies of the same author: GIFT (feature tracker), LiePP (Lie groups), and for the Python scripts `pylie`.
- `configs/EQVIO_config_EuRoC_stationary.yaml`: tuned settings. Its noise values, 40 features and 1.93 px feature noise
  are those of the paper's Table 2.
- `configs/EQVIO_results_EuRoC_stationary.yaml`: the authors' result for each sequence. Its position values round to
  Table 3. It also holds the attitude, which the paper does not print.
- `scripts/euroc_sequences.yaml`: start times. The Machine Hall sequences start after the calibration motion
  (MH_01 40 s, MH_02 35 s, MH_03 10 s, MH_04 17 s, MH_05 18 s), the Vicon room sequences at 0. The author says the same in
  issue 3. We did not find this in the text of the arXiv version (v3).
- Commit of the paper: configuration and results date from 97acd44 (2022-12-16). Later commits add a FAST option (off),
  the rosbag reader fix, the viewer's ground truth and the Python scripts. The default branch (3bcc01a) was used, and
  97acd44 was run as a check.

## Steps

1. Read the paper (arXiv 2205.01980 v1-v3, Tables 3 and 4 also from the page image), the scripts, and the issues with
   their answers.
2. Wrote the criterion before the first run of the estimator: all sequences complete; position within 0.05 m of the
   authors on every sequence; mean position within 15 %; mean attitude within 25 %; mean time below 11.57 ms (OpenVINS,
   the next fastest system in Table 4). The paper's absolute time was not judged, because the CPU differs. The criterion
   was not changed.
3. Data: MH_01-05, V1_03 and V2_02 were at hand as bags, V2_01 in the ASL format. `robotics.ethz.ch` timed out in every
   attempt (http and https, over 40 minutes), and so did `rpg.ifi.uzh.ch` and `fpv.ifi.uzh.ch`.
4. The authors ran the ASL format, not bags. This matters: the ASL reader loads images with three channels and tracks on
   them, while the bag reader gives one channel. The bags were therefore converted (`docker/bag_to_asl.py`: PNG images
   and IMU values without loss). The ground truth is the `data.csv` of the ASL release.
5. Build on Ubuntu 22.04 with the README options, without ROS. The submodule URLs need ssh keys, so the pinned commits
   are cloned over https. The build type is RelWithDebInfo, set by GIFT.
6. Evaluation with the authors' `analysis_tools.py` and `pylie` (1feb1cc, August 2024). The plots, which need LaTeX, are
   skipped. An independent NumPy evaluation was added with SE(3), yaw plus position, and Sim(3) alignment.
7. First demo without data: `eqvio_sim` had written nothing after 4 minutes, at 100 % of a CPU. It gives the filter
   every point of the world as initial state, and the configuration has 5000 points (a covariance of 15021 rows). With
   200 points it runs in 2 s.
8. That simulation was first checked against a limit of 0.10 m that we had made up, and it failed with 0.196 m (52.6 m
   path, no alignment). The paper gives no value for this setting, so the error is now printed and not judged. The demo
   without data passes on the unit tests and on a complete, finite simulation. This is separate from the criterion in
   step 2.
9. Paper-era commit 97acd44: its GIFT (8f504b9) does not compile with Eigen 3.4.0 (`EgoMotion.cpp:225`), so the
   author's fix of five days later (a774826) was used.

## Result

First full run (judged), `--cpus=2`:

| Sequence | Position RMSE ours [m] | Authors' file [m] | Paper Table 3 | Attitude ours [deg] | Authors' file [deg] |
| --- | --- | --- | --- | --- | --- |
| MH_01 | 0.1434 | 0.1434 | 0.14 | 2.156 | 2.154 |
| MH_02 | 0.2020 | 0.2040 | 0.20 | 1.313 | 1.232 |
| MH_03 | 0.0943 | 0.0943 | 0.09 | 1.142 | 1.142 |
| MH_04 | 0.2183 | 0.2192 | 0.22 | 1.025 | 1.027 |
| MH_05 | 0.2774 | 0.2774 | 0.28 | 1.297 | 1.297 |
| V1_03 | 0.1935 | 0.1935 | 0.19 | 3.636 | 3.636 |
| V2_01 | 0.1074 | 0.1074 | 0.11 | 1.267 | 1.266 |
| V2_02 | 0.1664 | 0.1666 | 0.17 | 2.983 | 2.988 |
| Mean of the 8 | 0.1754 | 0.1757 | 0.17 | 1.852 | 1.843 |

The paper's mean of 0.16 m is over 11 sequences. The path lengths also equal the authors' to 10 digits, so the time
windows and the ground truth are the same.

```
[demo] ok   all sequences complete
[demo] ok   position within 0.05 m of the authors on every sequence
[demo] ok   mean position within 15%
[demo] ok   mean attitude within 25%
[demo] ok   mean time below 11.57 ms
[demo] 8 of 11 sequences, 1 run(s)
[demo] RESULT: PASS
```

**Repetitions.** Five runs of the 8 sequences gave identical `IMUState.csv` files (compared in full), so the estimator
is deterministic on this machine. Commit 97acd44 gave the same RMSE to 4 digits on all 8; 6 of the 8 files are identical.

**Time per frame** (features + preprocessing + propagation + correction, first 10 frames skipped, as in the authors'
script). Paper: Ryzen 7 3700X, 8 cores. Here: i7-11700KF, load average 5 to 10 from other jobs.

| Run | MH_01 | MH_02 | MH_03 | MH_04 | MH_05 | V1_03 | V2_01 | V2_02 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper Table 4 | 5.13 | 4.87 | 5.99 | 5.88 | 5.36 | 5.20 | 5.74 | 5.33 | 5.44 |
| Judged, quota of 2 CPUs | 9.30 | 9.42 | 9.68 | 9.53 | 9.36 | 8.83 | 8.42 | 8.88 | 9.18 |
| Repeat 1, quota | 10.34 | 9.89 | 10.32 | 9.76 | 9.49 | 8.61 | 9.18 | 8.86 | 9.56 |
| Repeat 2, quota | 9.51 | 9.72 | 10.75 | 9.75 | 10.41 | 10.12 | 9.94 | 10.10 | 10.04 |
| Two pinned cores, 1 | 9.40 | 8.45 | 6.02 | 5.99 | 5.57 | 6.97 | 6.20 | 5.55 | 6.77 |
| Two pinned cores, 2 | 7.70 | 6.20 | 6.75 | 5.55 | 6.00 | 7.65 | 6.84 | 7.86 | 6.82 |

The feature tracker takes most of the time (5.6 of 6.8 ms). With only a CPU quota, is OpenCV starting one thread per
CPU of the computer and being throttled? Confirmed later, see "Test of this branch". An image build was
running during the repeats and the first pinned run.

**Alignment.** The authors' script computes a Sim(3) alignment and applies only its rotation and translation
(`pylie/analysis.py:26`, `SIM3.py:61`). That translation was computed for the scaled trajectory, so the result is not
the least-squares SE(3) alignment. It cannot give a lower error than the usual metric; the largest effect is on MH_02 (0.202 instead of 0.148 m):

| Alignment | MH_01 | MH_02 | MH_03 | MH_04 | MH_05 | V1_03 | V2_01 | V2_02 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Authors' script (as in Table 3) | 0.143 | 0.202 | 0.094 | 0.218 | 0.277 | 0.194 | 0.107 | 0.166 | 0.175 |
| SE(3), least squares | 0.137 | 0.148 | 0.094 | 0.218 | 0.277 | 0.190 | 0.103 | 0.166 | 0.167 |
| Yaw and position | 0.137 | 0.154 | 0.094 | 0.222 | 0.278 | 0.191 | 0.104 | 0.180 | 0.170 |

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/pvangoor__eqvio.git
cd pvangoor__eqvio
docker build -t eqvio .

# Unit tests and simulation, no data needed
docker run --rm eqvio

# EuRoC bag to ASL folder (not needed for sequences downloaded in the ASL format)
docker run --rm --user "$(id -u):$(id -g)" -v <bags>:/bags:ro -v <euroc>:/out eqvio \
    python3 /eqvio/docker/bag_to_asl.py /bags/MH_03_medium.bag /out/MH_03_medium --groundtruth /bags/<groundtruth>.csv

# Tables 3 and 4 for all sequences in <euroc> (<euroc>/MH_01_easy/mav0/...); --cpuset-cpus for stable times
docker run --rm --cpuset-cpus=0,1 --user "$(id -u):$(id -g)" -v <euroc>:/data:ro -v <results>:/results eqvio
```

## Limitations / notes

- V1_01, V1_02 and V2_03 were not run: EuRoC's original server did not answer. The demo includes them if they are present.
- UZH-FPV (Tables 6 and 7) was not run: its server did not answer. The other algorithms of the tables were not run.
- Attitude is compared with the authors' result file, not with the paper, which gives no attitude table.
- Containers ran with 2 CPUs and 24 GB, without GPU; the image was built with 3 jobs.
- Library versions differ from the paper's Ubuntu 20.04: OpenCV 4.5.4 and Eigen 3.4.0. Is this the cause of the small
  differences on MH_02 (2 mm, 0.08 deg)? Not confirmed.
- The parameters were tuned by the authors on EuRoC itself for a stationary start (issues 3 and 9), so the table does not
  show the behaviour on other data or with a moving start.

## Reviewer note (2026-12-30)
- The eight trajectories of the judged run were scored again with a separate script (own alignment, linear interpolation of the ground truth). With the
  alignment of the authors' script: 0.143, 0.207, 0.094, 0.222, 0.280, 0.193, 0.108 and 0.166 m, within 4 mm of the authors' file on every sequence. With a
  least-squares SE(3) alignment: 0.137, 0.148, 0.094, 0.218, 0.277, 0.190, 0.103 and 0.166 m, as in the log. So the remark on the alignment holds, and it
  makes the published numbers slightly too high, not too low.
- The reference values were read from the authors' result file, and the criterion file is older than the first run. Times and attitude were not recomputed.
- **Success** stands for the EuRoC position table (Table 3) on the 8 sequences available, all within the limits. Three sequences and all UZH-FPV tables were not run.

## Test of this branch

2026-12-30, same computer (i7-11700KF, shared with other jobs), 2 CPUs and 24 GB, no GPU. The image was built from a fresh
clone of this branch. Against the replication, only comments in `Dockerfile` and `docker/run_demo.sh` changed.

- **Demo without data:** 7 of 7 test programs passed, the simulation finished, `RESULT: PASS`. These are the tests of EqVIO.
  The tests of GIFT are not built, because four of them need test images that are not in its repository.
- **EuRoC, 8 sequences, two pinned cores:** all five criteria met, `RESULT: PASS`. The eight `IMUState.csv` files are identical
  to those of the judged run. Mean time 7.20 ms per frame (6.26 to 9.00), with a load average of about 7.
- **Data:** `robotics.ethz.ch` was tried again and still did not answer, so V1_01, V1_02 and V2_03 are still missing.

**OpenCV threads.** V1_03 with a quota of 2 CPUs on a computer with 16 logical CPUs, two rounds. The number of threads was set
with `cv::setNumThreads` from a small preloaded library:

| Setting | ms per frame | Threads of the program | Throttled periods per run |
| --- | --- | --- | --- |
| Default | 8.97, 9.11 | 23 | 222, 225 |
| 2 threads | 5.44, 5.08 | 9 to 10 | 112, 106 |
| 1 thread | 5.16, 5.38 | 8 | 59, 50 |

So the slower times in the table above come from our CPU quota, not from EqVIO. The variable `OPENCV_FOR_THREADS_NUM` had no
effect in this OpenCV (8.96 and 9.11 ms, 23 threads). Pinning the container to two cores also works (MH_03, V1_03 and V2_01:
mean 5.99 and 5.72 ms, against 9.80 and 9.60 ms with the quota).

**Simulation.** `eqvio_sim` gives the filter all points as initial state. Without `--fullState`, the points that are not visible
are removed again at the first image. The simulations of the paper have 100 or 120 points, so 5000 is not their setting; the
200 points of the demo are our choice. The paper's layout (square trajectory, 4 walls with 25 points each, 200 s) runs in 7 s. We
did not repeat the consistency study. As a test in a copy, the initial landmarks were cleared unless `--fullState` is given:
5000 points then finish in 17 s (0.159 m), and with 200 and 800 points the error is the same to 1 mm as before (0.196 and
0.139 m). The files are not identical.

**Building without an SSH key.** `git clone --recursive` stops with `Permission denied (publickey)`. With `https://github.com/` in
the three URLs of `.gitmodules`, a plain clone, `cmake` and the build work, and the EqVIO tests pass. `CMakeLists.txt`
calls `git submodule update --remote`, so the build takes the newest commit of each submodule. Today this differs from the
recorded commit only for argparse. This build also used the newest `main` of googletest.

**pylie.** The alignment is the same in the current version (0.2.5). But since 0.2.2 `Trajectory.truncate()` returns a new
trajectory, and `scripts/analysis_tools.py` (lines 117 and 118) ignores the return value. For the trajectories of the judged run:

| pylie | MH_01 | MH_02 | V1_03 |
| --- | --- | --- | --- |
| 1feb1cc (used here) | 0.1434 m, 2.156 deg | 0.2020 m, 1.313 deg | 0.1935 m, 3.636 deg |
| 0.2.5 | 0.1496 m, 2.442 deg | 0.2011 m, 3.400 deg | 0.1960 m, 3.634 deg |
| 0.2.5, return value assigned | 0.1434 m, 2.158 deg | 0.2021 m, 1.315 deg | 0.1935 m, 3.636 deg |
