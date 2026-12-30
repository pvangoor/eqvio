"""Write the cam0 images and the IMU of a EuRoC rosbag as an ASL folder, the format of the authors' runs."""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

CAMERA, IMU = "/cam0/image_raw", "/imu0"
# cam0/sensor.yaml of the EuRoC ASL release (the same camera and values in all sequences).
SENSOR = """sensor_type: camera
T_BS:
  cols: 4
  rows: 4
  data: [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975,
         0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768,
        -0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [458.654, 457.296, 367.215, 248.375]
distortion_model: radial-tangential
distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path, help="sequence folder to create")
    parser.add_argument("--groundtruth", type=Path, help="state_groundtruth_estimate0/data.csv of the sequence")
    args = parser.parse_args()

    mav = args.output / "mav0"
    images = mav / "cam0" / "data"
    images.mkdir(parents=True, exist_ok=True)
    (mav / "imu0").mkdir(exist_ok=True)
    (mav / "cam0" / "sensor.yaml").write_text(SENSOR)

    frames, inertial = [], []
    with AnyReader([args.bag], default_typestore=get_typestore(Stores.ROS1_NOETIC)) as reader:
        wanted = [c for c in reader.connections if c.topic in (CAMERA, IMU)]
        for connection, _, raw in reader.messages(connections=wanted):
            msg = reader.deserialize(raw, connection.msgtype)
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if connection.topic == IMU:
                w, a = msg.angular_velocity, msg.linear_acceleration
                inertial.append((stamp, w.x, w.y, w.z, a.x, a.y, a.z))
                continue
            if msg.encoding != "mono8":
                raise SystemExit(f"unexpected image encoding {msg.encoding}")
            image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width]
            cv2.imwrite(str(images / f"{stamp}.png"), image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            frames.append(stamp)

    with open(mav / "cam0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],filename\n")
        f.writelines(f"{t},{t}.png\n" for t in sorted(frames))
    with open(mav / "imu0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n")
        f.writelines(",".join(repr(v) for v in row) + "\n" for row in sorted(inertial))
    if args.groundtruth:
        (mav / "state_groundtruth_estimate0").mkdir(exist_ok=True)
        shutil.copyfile(args.groundtruth, mav / "state_groundtruth_estimate0" / "data.csv")
    print(f"{args.output.name}: {len(frames)} images, {len(inertial)} IMU samples, "
          f"{(max(frames) - min(frames)) / 1e9:.1f} s")


if __name__ == "__main__":
    main()
