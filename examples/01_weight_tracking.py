"""Weight tracking: estimate a constant weight from a noisy scale.

State x = [weight]. The weight does not change, so F = 1 and Q = 0.
The filter then behaves like a running average that also reports its own
uncertainty.

Usage: python 01_weight_tracking.py [--plot]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman_filter import KalmanFilter

TRUE_WEIGHT = 70.0  # kg
SCALE_STD = 0.8  # kg
STEPS = 50


def run(seed=42):
    rng = np.random.default_rng(seed)
    truth = np.full((STEPS, 1), TRUE_WEIGHT)
    measurements = truth + rng.normal(0, SCALE_STD, size=(STEPS, 1))

    # Initial guess of 60 kg with a large variance: "I really do not know"
    kf = KalmanFilter(F=1, H=1, Q=0, R=SCALE_STD**2, x0=60, P0=100)

    estimates = np.empty((STEPS, 1))
    for k, z in enumerate(measurements):
        kf.predict()
        estimates[k] = kf.update(z)

    return {"truth": truth, "measurements": measurements, "estimates": estimates}


def plot(result):
    import matplotlib.pyplot as plt

    plt.plot(result["measurements"], ".", label="scale reading")
    plt.plot(result["truth"], label="true weight")
    plt.plot(result["estimates"], label="estimate")
    plt.xlabel("step")
    plt.ylabel("weight (kg)")
    plt.title("Weight tracking")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    result = run()
    truth = result["truth"]
    for name in ("measurements", "estimates"):
        error = np.sqrt(np.mean((result[name] - truth) ** 2))
        print(f"{name:>12} RMSE: {error:.3f} kg")
    print(f"final estimate: {result['estimates'][-1, 0]:.3f} kg (true {TRUE_WEIGHT})")
    if "--plot" in sys.argv:
        plot(result)
