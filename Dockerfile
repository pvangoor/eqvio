# EqVIO: An Equivariant Filter for Visual Inertial Odometry (T-RO 2023) - CPU only, headless.
#
# Build:
#   docker build -t eqvio .
#
# Without data: the unit tests and the built-in simulation.
#   docker run --rm eqvio
#
# EuRoC accuracy and timing (Tables 3 and 4 of the paper). <euroc> holds one folder per
# sequence in the ASL format (<euroc>/MH_01_easy/mav0/...), as in the authors' experiments.
#   docker run --rm -v <euroc>:/data:ro -v <results>:/results eqvio
#   docker run --rm -v <euroc>:/data:ro -v <results>:/results eqvio \
#       python3 /eqvio/docker/run_euroc.py --runs 3 MH_03_medium
# <results> must be writable by uid 1000 (or add --user "$(id -u):$(id -g)").
# Add --cpuset-cpus=0,1 rather than --cpus=2 to limit the CPU: OpenCV starts one thread per CPU that it sees, and a
# quota then makes them wait for each other (9.0 instead of 5.3 ms per frame in our test).
#
# EuRoC rosbag -> ASL folder (the ground truth is the data.csv of the ASL release):
#   docker run --rm -v <bags>:/bags:ro -v <euroc>:/out eqvio \
#       python3 /eqvio/docker/bag_to_asl.py /bags/MH_01_easy.bag /out/MH_01_easy --groundtruth /bags/MH_01_gt.csv
FROM ubuntu:22.04

ARG JOBS=3
# The submodule commits recorded at eqvio 3bcc01a, and the authors' pylie (needed by scripts/) of the same week.
# From pylie 0.2.2 on, Trajectory.truncate() returns a new trajectory, and scripts/analysis_tools.py does not use it.
ARG GIFT_COMMIT=a4ed38705e79028d2ba48008c3dd9f56e17e5def
ARG LIEPP_COMMIT=574f54300b245af17d528d99012937b243eb735d
ARG ARGPARSE_COMMIT=eba16b3773a2f36397199b303d845618f49472fc
ARG PYLIE_COMMIT=1feb1cc
ARG GTEST_TAG=v1.15.2

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake freeglut3-dev git libeigen3-dev \
        libopencv-dev libyaml-cpp-dev python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir numpy==1.26.4 scipy==1.13.1 matplotlib==3.9.2 PyYAML==6.0.2 \
        rosbags==0.10.6 opencv-python-headless==4.10.0.84

# The submodule URLs use ssh (git@github.com), so the pinned commits are cloned over https.
WORKDIR /eqvio
RUN git clone -q https://github.com/pvangoor/GIFT external/GIFT \
    && git -C external/GIFT checkout -q "$GIFT_COMMIT" \
    && git clone -q https://github.com/pvangoor/LiePP external/LiePP \
    && git -C external/LiePP checkout -q "$LIEPP_COMMIT" \
    && git clone -q https://github.com/p-ranav/argparse external/argparse \
    && git -C external/argparse checkout -q "$ARGPARSE_COMMIT" \
    && git clone -q https://github.com/pvangoor/pylie /opt/pylie \
    && git -C /opt/pylie checkout -q "$PYLIE_COMMIT"

COPY CMakeLists.txt EQVIO_config_template.yaml intrinsics.yaml README.md LICENSE ./
COPY configs ./configs
COPY docs ./docs
COPY include ./include
COPY libs ./libs
COPY scripts ./scripts
COPY src ./src
COPY test ./test

# Same options as the README without ROS; googletest pinned instead of its moving main branch.
RUN sed -i "s/GIT_TAG  *main/GIT_TAG ${GTEST_TAG}/" test/GTestCMakeLists.txt.in \
    && cmake -S . -B build -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    && cmake --build build -j"$JOBS"

COPY docker ./docker

ENV PYTHONPATH=/opt/pylie/src:/eqvio/scripts MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib \
    EUROC_DIR=/data OUTPUT_DIR=/results PYTHONUNBUFFERED=1
RUN useradd --create-home --uid 1000 eqvio && mkdir -p /results build/Testing && chown eqvio /results build/Testing
USER eqvio
CMD ["bash", "/eqvio/docker/run_demo.sh"]
