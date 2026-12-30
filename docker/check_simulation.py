"""Position error of eqvio_sim against its own true trajectory. The paper gives no reference for this setting."""
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    folder = Path(sys.argv[1])
    est = np.genfromtxt(folder / "IMUState.csv", delimiter=",", skip_header=1, usecols=range(4))
    tru = np.genfromtxt(folder / "trueState.csv", delimiter=",", skip_header=1, usecols=range(4))
    if len(est) == 0 or len(est) != len(tru) or not np.isfinite(est).all():
        print("[demo] simulation: incomplete or not finite")
        return 1
    rmse = float(np.sqrt(np.mean(np.sum((est[:, 1:] - tru[:, 1:]) ** 2, axis=1))))
    length = float(np.sum(np.linalg.norm(np.diff(tru[:, 1:], axis=0), axis=1)))
    print(f"[demo] simulation: {len(est)} frames, {length:.1f} m, position RMSE {rmse:.3f} m without alignment "
          "(for information, not judged)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
