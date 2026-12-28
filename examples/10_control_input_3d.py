"""3D tracking with control input, control noise and process noise.

State x = [px, vx, ax, py, vy, ay, pz, vz, az].

The control input u is the commanded jerk (rate of change of acceleration) on
each axis. The actuator applies it imperfectly, u + n with n ~ N(0, Su), and
outside disturbances add process noise w ~ N(0, Qw):

    x_k = F x_{k-1} + B (u_k + n_k) + w_k

The filter only knows the command u_k. The actuator error is part of what it
cannot predict, so it goes into the process noise it is given:

    Q = Qw + B Su B^T

Qw is the continuous white-noise-jerk model.

The axes are independent, so every matrix is the 1D matrix repeated in blocks
along the diagonal, which np.kron(np.eye(AXES), M) builds.

Usage: python 10_control_input_3d.py [--plot]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman_filter import KalmanFilter

AXES = 3
DT = 0.5  # s
STEPS = 120
SENSOR_STD = 5.0  # m
CONTROL_STD = 0.2  # m/s^3, actuator error on each command
DISTURBANCE_PSD = 0.01  # m^2/s^5, strength of outside disturbances
COMMAND_PERIOD = 20.0  # s
COMMAND_PHASE = np.array([0.0, np.pi / 2, np.pi])  # rad, one per axis


def run(seed=42):
    rng = np.random.default_rng(seed)
    F1 = np.array([[1, DT, DT**2 / 2], [0, 1, DT], [0, 0, 1]])
    B1 = np.array([[DT**3 / 6], [DT**2 / 2], [DT]])
    Qw1 = DISTURBANCE_PSD * np.array(
        [
            [DT**5 / 20, DT**4 / 8, DT**3 / 6],
            [DT**4 / 8, DT**3 / 3, DT**2 / 2],
            [DT**3 / 6, DT**2 / 2, DT],
        ]
    )
    F = np.kron(np.eye(AXES), F1)
    B = np.kron(np.eye(AXES), B1)
    Qw = np.kron(np.eye(AXES), Qw1)
    H = np.kron(np.eye(AXES), [[1, 0, 0]])

    t = np.arange(STEPS) * DT
    commands = 0.4 * np.cos(2 * np.pi * t[:, None] / COMMAND_PERIOD + COMMAND_PHASE)

    truth = np.empty((STEPS, 3 * AXES))
    state = np.zeros(3 * AXES)
    for k, u in enumerate(commands):
        applied = u + rng.normal(0, CONTROL_STD, size=AXES)
        disturbance = rng.multivariate_normal(np.zeros(3 * AXES), Qw)
        state = F @ state + B @ applied + disturbance
        truth[k] = state
    measurements = truth @ H.T + rng.normal(0, SENSOR_STD, size=(STEPS, AXES))

    kf = KalmanFilter(
        F=F,
        B=B,
        H=H,
        Q=Qw + B @ B.T * CONTROL_STD**2,
        R=np.eye(AXES) * SENSOR_STD**2,
        x0=np.zeros(3 * AXES),
        P0=np.kron(np.eye(AXES), np.diag([25.0, 4.0, 1.0])),
    )

    estimates = np.empty_like(truth)
    for k, (u, z) in enumerate(zip(commands, measurements)):
        kf.predict(u=u)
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
    ax.set_title("3D tracking with control input")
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
