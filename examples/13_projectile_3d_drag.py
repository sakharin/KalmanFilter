"""3D projectile tracking with air resistance, using an extended Kalman filter.

State x = [px, vx, ax, py, vy, ay, pz, vz, az].

The x- and y-axes are horizontal and the z-axis is vertical. [ax, ay, az] is the
acceleration from everything except drag. The filter is not told gravity: it
estimates it as az. Air resistance acts against the velocity:

    total acceleration = [ax, ay, az] - DRAG * |v| * v

|v| depends on all three velocities, so the model is nonlinear and couples the
axes. The filter predicts with the model f(x) itself and propagates the
covariance with its Jacobian. DRAG is assumed to be known.

For comparison, the linear filter from 12_projectile_3d.py, which knows nothing
about drag, runs on the same measurements.

Usage: python 13_projectile_3d_drag.py [--plot]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman_filter import ExtendedKalmanFilter, KalmanFilter

AXES = 3
DT = 0.1  # s
STEPS = 120
GRAVITY = 9.81  # m/s^2
DRAG = 0.002  # 1/m, equal to 0.5 * air density * Cd * area / mass
SENSOR_STD = 5.0  # m
INITIAL_VELOCITY = [25.0, 12.5, 76.0]  # m/s


def f(x, u):
    """Advance the state by DT, holding the total acceleration constant."""
    p, v, a = x[0::3], x[1::3], x[2::3]
    total = a - DRAG * np.linalg.norm(v) * v
    x_next = x.copy()
    x_next[0::3] = p + v * DT + total * DT**2 / 2
    x_next[1::3] = v + total * DT
    return x_next


def F_jacobian(x, u):
    """Derivative of f with respect to x."""
    v = x[1::3]
    speed = np.linalg.norm(v)
    # d(total acceleration)/dv = -DRAG * (|v| I + v v^T / |v|), zero at rest
    D = np.zeros((AXES, AXES))
    if speed > 0:
        D = -DRAG * (speed * np.eye(AXES) + np.outer(v, v) / speed)

    F = np.kron(np.eye(AXES), [[1, DT, DT**2 / 2], [0, 1, DT], [0, 0, 1]])
    F[0::3, 1::3] += D * DT**2 / 2
    F[1::3, 1::3] += D * DT
    return F


def run(seed=42):
    rng = np.random.default_rng(seed)
    F1 = np.array([[1, DT, DT**2 / 2], [0, 1, DT], [0, 0, 1]])
    F_linear = np.kron(np.eye(AXES), F1)
    H = np.kron(np.eye(AXES), [[1, 0, 0]])

    truth = np.empty((STEPS, 3 * AXES))
    state = np.array([0, 0, 0, 0, 0, 0, 0, 0, -GRAVITY])
    state[1::3] = INITIAL_VELOCITY
    for k in range(STEPS):
        state = f(state, None)
        truth[k] = state
    measurements = truth @ H.T + rng.normal(0, SENSOR_STD, size=(STEPS, AXES))

    settings = dict(
        H=H,
        Q=np.eye(AXES * 3) * 0.1**2,  # small allowance for model error
        R=np.eye(AXES) * SENSOR_STD**2,
        x0=np.zeros(3 * AXES),
        P0=np.kron(np.eye(AXES), np.diag([25.0, 100.0**2, 10.0**2])),
    )
    ekf = ExtendedKalmanFilter(f=f, F_jacobian=F_jacobian, **settings)
    linear = KalmanFilter(F=F_linear, **settings)

    estimates = np.empty_like(truth)
    linear_estimates = np.empty_like(truth)
    for k, z in enumerate(measurements):
        ekf.predict()
        estimates[k] = ekf.update(z)
        linear.predict()
        linear_estimates[k] = linear.update(z)

    return {
        "truth": truth,
        "measurements": measurements,
        "estimates": estimates,
        "linear_estimates": linear_estimates,
    }


def plot(result):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.plot(*result["measurements"].T, ".", label="measurement")
    # Each axis holds three states, so every third column is a position
    ax.plot(*result["truth"][:, ::3].T, label="truth")
    ax.plot(*result["estimates"][:, ::3].T, label="EKF estimate")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title("3D projectile with air resistance")
    ax.legend()

    # The difference between the filters is too small to see in the trajectory
    ax = fig.add_subplot(1, 3, 2)
    time = np.arange(1, STEPS + 1) * DT
    for key, label, color in (
        ("linear_estimates", "linear KF", "C3"),
        ("estimates", "EKF", "C2"),
    ):
        error = result[key][:, ::3] - result["truth"][:, ::3]
        ax.plot(time, np.linalg.norm(error, axis=1), color=color, label=label)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position error (m)")
    ax.legend()

    # The difference between velocities
    ax = fig.add_subplot(1, 3, 3)
    for key, label, color in (
        ("linear_estimates", "linear KF", "C3"),
        ("estimates", "EKF", "C2"),
    ):
        error = result[key][:, 1::3] - result["truth"][:, 1::3]
        ax.plot(time, np.linalg.norm(error, axis=1), color=color, label=label)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("velocity error (m/s)")
    ax.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    result = run()
    truth = result["truth"][:, ::3]
    for name, position in (
        ("measurements", result["measurements"]),
        ("linear KF", result["linear_estimates"][:, ::3]),
        ("estimates", result["estimates"][:, ::3]),
    ):
        distance = np.linalg.norm(position - truth, axis=1)
        print(
            f"{name:>12} position RMSE: {np.sqrt(np.mean(distance**2)):.3f} m"
        )
    if "--plot" in sys.argv:
        plot(result)
