"""1D tracking with acceleration that changes randomly (process noise).

State x = [position, velocity, acceleration]. Each step a random jerk
j ~ N(0, JERK_STD^2) acts for DT seconds, so the process noise is w = G j with
G = [DT^3/6, DT^2/2, DT] and covariance Q = G G^T JERK_STD^2.

Usage: python 05_process_noise_1d.py [--plot]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman_filter import KalmanFilter

DT = 0.5  # s
STEPS = 120
JERK_STD = 0.3  # m/s^3
SENSOR_STD = 5.0  # m


def run(seed=42):
    rng = np.random.default_rng(seed)
    F = np.array([[1, DT, DT**2 / 2], [0, 1, DT], [0, 0, 1]])
    G = np.array([DT**3 / 6, DT**2 / 2, DT])

    truth = np.empty((STEPS, 3))
    state = np.array([0.0, 2.0, 0.0])
    for k in range(STEPS):
        state = F @ state + G * rng.normal(0, JERK_STD)
        truth[k] = state
    measurements = truth[:, :1] + rng.normal(0, SENSOR_STD, size=(STEPS, 1))

    kf = KalmanFilter(
        F=F,
        H=[[1, 0, 0]],
        Q=np.outer(G, G) * JERK_STD**2,
        R=SENSOR_STD**2,
        x0=[0, 0, 0],
        P0=np.diag([25.0, 25.0, 4.0]),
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
    fig.suptitle("With process noise")
    plt.show()


if __name__ == "__main__":
    result = run()
    truth = result["truth"][:, 0]
    for name in ("measurements", "estimates"):
        error = np.sqrt(np.mean((result[name][:, 0] - truth) ** 2))
        print(f"{name:>12} position RMSE: {error:.3f} m")
    if "--plot" in sys.argv:
        plot(result)
