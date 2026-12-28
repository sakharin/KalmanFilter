"""1D tracking with control input, control noise and process noise.

State x = [position, velocity, acceleration].

The control input u is the commanded jerk (rate of change of acceleration) on
each axis. The actuator applies it imperfectly, u + n with n ~ N(0, Su), and
outside disturbances add process noise w ~ N(0, Qw):

    x_k = F x_{k-1} + B (u_k + n_k) + w_k

The filter only knows the command u_k. The actuator error is part of what it
cannot predict, so it goes into the process noise it is given:

    Q = Qw + B Su B^T

Qw is the continuous white-noise-jerk model.

Usage: python 08_control_input_1d.py [--plot]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman_filter import KalmanFilter

DT = 0.5  # s
STEPS = 120
SENSOR_STD = 5.0  # m
CONTROL_STD = 0.2  # m/s^3, actuator error on each command
DISTURBANCE_PSD = 0.01  # m^2/s^5, strength of outside disturbances
COMMAND_PERIOD = 20.0  # s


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

    t = np.arange(STEPS) * DT
    commands = 0.4 * np.cos(2 * np.pi * t / COMMAND_PERIOD)[:, None]

    truth = np.empty((STEPS, 3))
    state = np.zeros(3)
    for k, u in enumerate(commands):
        applied = u + rng.normal(0, CONTROL_STD, size=1)
        disturbance = rng.multivariate_normal(np.zeros(3), Qw1)
        state = F1 @ state + B1 @ applied + disturbance
        truth[k] = state
    measurements = truth[:, :1] + rng.normal(0, SENSOR_STD, size=(STEPS, 1))

    kf = KalmanFilter(
        F=F1,
        B=B1,
        H=[[1, 0, 0]],
        Q=Qw1 + B1 @ B1.T * CONTROL_STD**2,
        R=SENSOR_STD**2,
        x0=[0, 0, 0],
        P0=np.diag([25.0, 4.0, 1.0]),
    )

    estimates = np.empty_like(truth)
    for k, (u, z) in enumerate(zip(commands, measurements)):
        kf.predict(u=u)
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
    fig.suptitle("With control input")
    plt.show()


if __name__ == "__main__":
    result = run()
    truth = result["truth"][:, 0]
    for name in ("measurements", "estimates"):
        error = np.sqrt(np.mean((result[name][:, 0] - truth) ** 2))
        print(f"{name:>12} position RMSE: {error:.3f} m")
    if "--plot" in sys.argv:
        plot(result)
