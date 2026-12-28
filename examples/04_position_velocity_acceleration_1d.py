"""1D tracking with position, velocity and acceleration.

State x = [position, velocity, acceleration], constant acceleration motion.
Only position is measured.

Usage: python 04_position_velocity_acceleration_1d.py [--plot]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman_filter import KalmanFilter

DT = 0.5  # s
STEPS = 100
TRUE_V0 = 2.0  # m/s
TRUE_ACCELERATION = 0.5  # m/s^2
SENSOR_STD = 10.0  # m


def run(seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(1, STEPS + 1) * DT
    truth = np.column_stack(
        [
            TRUE_V0 * t + 0.5 * TRUE_ACCELERATION * t**2,
            TRUE_V0 + TRUE_ACCELERATION * t,
            np.full(STEPS, TRUE_ACCELERATION),
        ]
    )
    measurements = truth[:, :1] + rng.normal(0, SENSOR_STD, size=(STEPS, 1))

    kf = KalmanFilter(
        F=[[1, DT, DT**2 / 2], [0, 1, DT], [0, 0, 1]],
        H=[[1, 0, 0]],
        Q=np.zeros((3, 3)),  # the motion model is exact
        R=SENSOR_STD**2,
        x0=[0, 0, 0],
        P0=np.diag([100.0, 100.0, 10.0]),
    )

    estimates = np.empty_like(truth)
    for k, z in enumerate(measurements):
        kf.predict()
        estimates[k] = kf.update(z)

    return {"truth": truth, "measurements": measurements, "estimates": estimates}


def plot(result):
    import matplotlib.pyplot as plt

    labels = ["position (m)", "velocity (m/s)", "acceleration (m/s^2)"]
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
    fig.suptitle("Position, velocity and acceleration")
    plt.show()


if __name__ == "__main__":
    result = run()
    truth = result["truth"][:, 0]
    for name in ("measurements", "estimates"):
        error = np.sqrt(np.mean((result[name][:, 0] - truth) ** 2))
        print(f"{name:>12} position RMSE: {error:.3f} m")
    if "--plot" in sys.argv:
        plot(result)
