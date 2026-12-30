#!/usr/bin/env bash
# Default demo: the EuRoC tables if sequences are mounted at $EUROC_DIR, else unit tests and simulation.
set -euo pipefail
EUROC_DIR="${EUROC_DIR:-/data}"

if compgen -G "$EUROC_DIR/*/mav0/imu0/data.csv" > /dev/null; then
    exec python3 /eqvio/docker/run_euroc.py
fi

echo "[demo] no EuRoC sequence at $EUROC_DIR: running the unit tests and the simulation"
out="$(mktemp -d)"
status=PASS
(cd /eqvio/build && ctest --output-on-failure) || status=FAIL
# eqvio_sim starts the filter with every point of the world in its state and removes the unseen ones at the first
# image. With the 5000 points of the EuRoC configuration this takes many minutes. We use 200 points (our choice; the
# simulations of the paper have 100 or 120).
sed 's/numPoints: 5000/numPoints: 200/' /eqvio/configs/EQVIO_config_EuRoC_stationary.yaml > "$out/config.yaml"
/eqvio/build/eqvio_sim "$out/config.yaml" --output "$out/sim/" \
    | tr '\r' '\n' | tail -n 3
python3 /eqvio/docker/check_simulation.py "$out/sim" || status=FAIL
echo "[demo] RESULT: $status"
[ "$status" = PASS ]
