"""1D tracking with position as the only state.

State x = [position]. The object drifts randomly, modelled as a random walk:
F = 1 and Q is the variance of one step of drift.

Usage: python 02_position_1d.py [--plot]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman_filter import KalmanFilter

DT = 1.0  # s
STEPS = 100
DRIFT_STD = 0.5  # m per step
SENSOR_STD = 3.0  # m


def run(seed=42):
    rng = np.random.default_rng(seed)
    truth = np.cumsum(rng.normal(0, DRIFT_STD, size=(STEPS, 1)), axis=0)
    measurements = truth + rng.normal(0, SENSOR_STD, size=(STEPS, 1))

    kf = KalmanFilter(F=1, H=1, Q=DRIFT_STD**2, R=SENSOR_STD**2, x0=0, P0=10)

    estimates = np.empty_like(truth)
    for k, z in enumerate(measurements):
        kf.predict()
        estimates[k] = kf.update(z)

    return {"truth": truth, "measurements": measurements, "estimates": estimates}


def plot(result):
    import matplotlib.pyplot as plt

    labels = ["position (m)"]
    fig, axes = plt.subplots(len(labels), 1, sharex=True, squeeze=False)
    axes = axes[:, 0]
    time = np.arange(1, len(result["truth"]) + 1) * DT
    axes[0].plot(time, result["measurements"][:, 0], ".", label="measurement")
    for i, (ax, label) in enumerate(zip(axes, labels)):
        ax.plot(time, result["truth"][:, i], color="C1", label="truth")
        ax.plot(time, result["estimates"][:, i], color="C2", label="estimate")
        ax.set_ylabel(label)
        ax.legend()
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Position only")
    plt.show()


if __name__ == "__main__":
    result = run()
    truth = result["truth"][:, 0]
    for name in ("measurements", "estimates"):
        error = np.sqrt(np.mean((result[name][:, 0] - truth) ** 2))
        print(f"{name:>12} position RMSE: {error:.3f} m")
    if "--plot" in sys.argv:
        plot(result)
