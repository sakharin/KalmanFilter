"""3D projectile tracking.

State x = [px, vx, ax, py, vy, ay, pz, vz, az].

The x- and y-axes are horizontal and the z-axis is vertical. The filter is not told gravity: it estimates it as
the vertical acceleration. It starts from zero, so P0 must be wide enough to
cover the unknown launch velocity and gravity.

The axes are independent, so every matrix is the 1D matrix repeated in blocks
along the diagonal, which np.kron(np.eye(AXES), M) builds.

Usage: python 12_projectile_3d.py [--plot]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman_filter import KalmanFilter

AXES = 3
DT = 0.1  # s
STEPS = 150
GRAVITY = 9.81  # m/s^2
SENSOR_STD = 5.0  # m
INITIAL_VELOCITY = [25.0, 12.5, 76.0]  # m/s


def run(seed=42):
    rng = np.random.default_rng(seed)
    F1 = np.array([[1, DT, DT**2 / 2], [0, 1, DT], [0, 0, 1]])
    F = np.kron(np.eye(AXES), F1)
    H = np.kron(np.eye(AXES), [[1, 0, 0]])

    truth = np.empty((STEPS, 3 * AXES))
    state = np.array([0, 0, 0, 0, 0, 0, 0, 0, -GRAVITY])
    state[1::3] = INITIAL_VELOCITY
    for k in range(STEPS):
        state = F @ state
        truth[k] = state
    measurements = truth @ H.T + rng.normal(0, SENSOR_STD, size=(STEPS, AXES))

    kf = KalmanFilter(
        F=F,
        H=H,
        Q=np.eye(AXES * 3) * 0.1**2,  # small allowance for model error
        R=np.eye(AXES) * SENSOR_STD**2,
        x0=np.zeros(3 * AXES),
        P0=np.kron(np.eye(AXES), np.diag([25.0, 100.0**2, 10.0**2])),
    )

    estimates = np.empty_like(truth)
    for k, z in enumerate(measurements):
        kf.predict()
        estimates[k] = kf.update(z)

    return {"truth": truth, "measurements": measurements, "estimates": estimates}


def plot(result):
    import matplotlib.pyplot as plt

    ax = plt.figure().add_subplot(projection="3d")
    ax.plot(*result["measurements"].T, ".", label="measurement")
    # Each axis holds three states, so every third column is a position
    ax.plot(*result["truth"][:, ::3].T, label="truth")
    ax.plot(*result["estimates"][:, ::3].T, label="estimate")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title("3D projectile tracking")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    result = run()
    truth = result["truth"][:, ::3]
    for name, position in (
        ("measurements", result["measurements"]),
        ("estimates", result["estimates"][:, ::3]),
    ):
        distance = np.linalg.norm(position - truth, axis=1)
        print(f"{name:>12} position RMSE: {np.sqrt(np.mean(distance**2)):.3f} m")
    if "--plot" in sys.argv:
        plot(result)
