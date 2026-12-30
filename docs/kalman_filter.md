# The Kalman filter

A Kalman filter estimates the hidden state of a system from a motion model and
noisy sensor readings. It runs recursively: each step it **predicts** where the
state should be, then **updates** that prediction with the new measurement. It
keeps only the current estimate and its uncertainty, so it is cheap enough for
real-time and embedded loops.

## System model

At discrete time step *k*:

$$\mathbf{x}_k = \mathbf{F}_k \mathbf{x}_{k-1} + \mathbf{B}_k \mathbf{u}_k + \mathbf{w}_k,\qquad \mathbf{w}_k \sim \mathcal{N}(0, \mathbf{Q}_k)$$

$$\mathbf{z}_k = \mathbf{H}_k \mathbf{x}_k + \mathbf{v}_k,\qquad \mathbf{v}_k \sim \mathcal{N}(0, \mathbf{R}_k)$$

| Symbol | Meaning | Shape |
|---|---|---|
| x | state | n |
| P | state estimate covariance (uncertainty) | n × n |
| F | state transition matrix | n × n |
| B | control input matrix | n × l |
| u | control input | l |
| Q | process noise covariance | n × n |
| z | measurement | m |
| H | observation matrix (maps state to measurement) | m × n |
| R | measurement noise covariance | m × m |

## Algorithm

**1. Initialise** the estimate x̂₀|₀ and covariance P₀|₀. If you have little
idea of the initial state, make P₀ large.

**2. Predict** (time update):

$$\hat{\mathbf{x}}_{k|k-1} = \mathbf{F}_k \hat{\mathbf{x}}_{k-1|k-1} + \mathbf{B}_k \mathbf{u}_k$$

$$\mathbf{P}_{k|k-1} = \mathbf{F}_k \mathbf{P}_{k-1|k-1} \mathbf{F}_k^T + \mathbf{Q}_k$$

**3. Update** (measurement update):

$$\mathbf{y}_k = \mathbf{z}_k - \mathbf{H}_k \hat{\mathbf{x}}_{k|k-1} \quad\text{(innovation)}$$

$$\mathbf{S}_k = \mathbf{H}_k \mathbf{P}_{k|k-1} \mathbf{H}_k^T + \mathbf{R}_k \quad\text{(innovation covariance)}$$

$$\mathbf{K}_k = \mathbf{P}_{k|k-1} \mathbf{H}_k^T \mathbf{S}_k^{-1} \quad\text{(Kalman gain)}$$

$$\hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}_k \mathbf{y}_k$$

$$\mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k) \mathbf{P}_{k|k-1}$$

The code computes the last line in the equivalent *Joseph form*,
(I − KH) P (I − KH)ᵀ + K R Kᵀ. The short form loses precision through rounding
when P is very large compared with R, as it is after a vague initial guess.

## Intuition

The gain K decides how far to move from the prediction towards the measurement.

* Large **R** (noisy sensor) → small K → trust the model.
* Large **Q** (unpredictable motion) → large K → trust the sensor.
* Q = 0 says the model is exact. The gain then keeps shrinking and the filter
  gradually stops listening to new data. If the real system can deviate from the
  model at all, give it some Q.

## Applications

* Navigation: fusing GPS, inertial sensors and wheel odometry.
* Radar and camera tracking of aircraft, vehicles and people.
* Robotics: localisation and state feedback for control.
* Sensor smoothing: scales, temperature, battery charge, fuel level.
* Economics and finance: estimating trends hidden in noisy series.

## Building the matrices

This walks through [`examples/05_process_noise_1d.py`](../examples/05_process_noise_1d.py),
with state **x** = [position, velocity, acceleration] and time step Δt = 0.5 s.
Everything follows from one assumption: over each step the acceleration changes
at a constant random rate, the *jerk* j ~ N(0, σ²ⱼ), independent between steps.

### F: how the state moves on its own

Constant-acceleration kinematics give one equation per state:

$$p_k = p + v\,\Delta t + \tfrac{1}{2} a\,\Delta t^2,\qquad v_k = v + a\,\Delta t,\qquad a_k = a$$

$$\mathbf{F} = \begin{bmatrix} 1 & \Delta t & \Delta t^2/2 \\ 0 & 1 & \Delta t \\ 0 & 0 & 1 \end{bmatrix}$$

The last row predicts an unchanged acceleration because the random jerk averages
zero.

### G: how one jerk affects the state

Integrating a constant jerk j over one step changes the acceleration by jΔt, the
velocity by jΔt²/2 and the position by jΔt³/6. So the process noise is
**w** = **G** j with

$$\mathbf{G} = \begin{bmatrix} \Delta t^3/6 \\ \Delta t^2/2 \\ \Delta t \end{bmatrix}$$

### Q: how uncertain each prediction is

**Q** is the covariance of **w**. **G** is fixed and only j is random:

$$\mathbf{Q} = E[\mathbf{w}\mathbf{w}^T] = \mathbf{G}\,E[j^2]\,\mathbf{G}^T = \mathbf{G}\mathbf{G}^T \sigma_j^2$$

* The off-diagonal terms are not zero, because one jerk pushes position,
  velocity and acceleration the same way.
* **Q** has rank 1, because there is only one random source per step. That is
  expected.

```python
import numpy as np

dt, jerk_std = 0.5, 0.3
G = np.array([dt**3 / 6, dt**2 / 2, dt])
Q = np.outer(G, G) * jerk_std**2

print(Q.round(6))
print("std added per step:", np.sqrt(np.diag(Q)).round(4))  # p, v, a
assert np.linalg.matrix_rank(Q) == 1
```

With real data you do not know σⱼ. Raise it if the estimate lags behind real
manoeuvres, and lower it if the estimate is too jittery.

### x0 and P0: the first guess and how far to trust it

**x0** is the initial estimate and **P0** is its covariance, so each diagonal
entry is the square of how far off you think that guess could be. The example
uses x0 = [0, 0, 0] and P0 = diag(25, 25, 4): standard deviations of 5 m, 5 m/s
and 2 m/s². These are judgement calls, not derived values. The true start is
[0, 2, 0], so the velocity error of 2 m/s is well within what **P0** allows.

The off-diagonal zeros assume no link between the initial errors. The filter
builds up those links through **F**, which is how it learns velocity and
acceleration from position readings alone.

A large **P0** makes the filter lean on the first measurements. A **P0** that is
too small makes it cling to a wrong **x0** and converge slowly.

### H and R: the sensor

Only position is measured, so **H** = [1, 0, 0]. **R** is the variance of the
sensor noise: 5² = 25 m².

### Qw1: outside disturbances in the control-input examples

[`examples/08_control_input_1d.py`](../examples/08_control_input_1d.py) has two
noise sources. The control input u is the commanded jerk, so **B** is the same
vector as **G** above. `Qw1` is the covariance from **outside disturbances**
(wind, bumps, drag) on one axis; actuator error is added separately.

Unlike example 05, where one random jerk is held for the whole step, the
disturbance here is a random jerk that **keeps fluctuating during the step**
(continuous white noise). A kick with time τ left in the step affects position,
velocity and acceleration at the end of the step by
**g**(τ) = [τ²/2, τ, 1]ᵀ. Adding up all these independent kicks, with
q = `DISTURBANCE_PSD`:

$$\mathbf{Q}_{w1} = q \int_0^{\Delta t} \mathbf{g}(\tau)\,\mathbf{g}(\tau)^T d\tau = q \begin{bmatrix} \Delta t^5/20 & \Delta t^4/8 & \Delta t^3/6 \\ \Delta t^4/8 & \Delta t^3/3 & \Delta t^2/2 \\ \Delta t^3/6 & \Delta t^2/2 & \Delta t \end{bmatrix}$$

The unit of q is m²/s⁵, and the acceleration variance it adds grows as
q × time. Because q is defined per unit of time, changing Δt does not change the
physical disturbance.

The filter is given both sources:

$$\mathbf{Q} = \mathbf{Q}_{w1} + \mathbf{B}\mathbf{B}^T \sigma_u^2$$

With Δt = 0.5 s, q = 0.01 and σᵤ = 0.2 m/s³:

| Source | During a step | Rank | Acceleration std per step |
|---|---|---|---|
| Disturbance (`Qw1`) | keeps fluctuating | 3 | 0.071 m/s² |
| Actuator error | constant, like the command | 1 | 0.100 m/s² |
| Both | | 3 | 0.122 m/s² |

The variances add, not the standard deviations.

```python
import numpy as np

dt, q, control_std = 0.5, 0.01, 0.2
Qw1 = q * np.array(
    [
        [dt**5 / 20, dt**4 / 8, dt**3 / 6],
        [dt**4 / 8, dt**3 / 3, dt**2 / 2],
        [dt**3 / 6, dt**2 / 2, dt],
    ]
)
B = np.array([[dt**3 / 6], [dt**2 / 2], [dt]])
Q = Qw1 + B @ B.T * control_std**2

stds = np.sqrt([Qw1[2, 2], B[2, 0] ** 2 * control_std**2, Q[2, 2]])
print(Qw1.round(6))
print("acceleration std:", stds.round(3))  # disturbance, actuator, both
assert np.allclose(stds.round(3), [0.071, 0.1, 0.122])
assert np.linalg.matrix_rank(Qw1) == 3
```

The continuous model is a modelling choice that keeps the two sources distinct.
If your disturbance is roughly constant over each step, use
`B @ B.T * sigma**2` for it, as example 05 does, and change both the simulation
and the filter.

### More than one axis

If the axes are independent, repeat each 1D matrix along the diagonal:
`np.kron(np.eye(axes), M)`.

## Using `KalmanFilter`

Install the dependencies with `pip install -r requirements.txt`. The class is
in [`src/kalman_filter.py`](../src/kalman_filter.py); put `src` on the import
path (for example `PYTHONPATH=src`).

```text
kf = KalmanFilter(F, H, Q, R, x0, P0, B=None)
kf.predict(u=None, F=None, B=None, Q=None)   # returns x predicted
kf.update(z, H=None, R=None)                 # returns x updated
kf.x, kf.P                                   # estimate and covariance
kf.y, kf.S, kf.K                             # from the last update
```

* Scalars are accepted wherever a size is 1.
* The optional arguments of `predict` and `update` replace a matrix for that
  step only.
* A missing measurement: call `predict` and skip `update`.
* Wrongly shaped input raises `ValueError`.

## Examples, simple to complex

Each block runs on its own.

### 1. One constant value

```python
from kalman_filter import KalmanFilter

kf = KalmanFilter(F=1, H=1, Q=0, R=0.64, x0=60, P0=100)
for z in [70.6, 69.1, 70.3, 69.8, 70.4]:
    kf.predict()
    kf.update(z)
    print(f"reading {z:.1f} -> estimate {kf.x[0]:.2f}, variance {kf.P[0, 0]:.3f}")
```

### 2. Position and velocity from position readings

```python
import numpy as np
from kalman_filter import KalmanFilter

dt = 1.0
kf = KalmanFilter(
    F=[[1, dt], [0, 1]],
    H=[[1, 0]],  # only position is measured
    Q=0.01 * np.eye(2),
    R=4.0,
    x0=[0, 0],
    P0=100 * np.eye(2),
)
for z in [2.3, 3.8, 6.4, 7.9, 10.2, 11.8]:
    kf.predict()
    position, velocity = kf.update(z)
    print(f"position {position:.2f}, velocity {velocity:.2f}")
```

### 3. Control input, irregular sampling and missing readings

```python
import numpy as np
from kalman_filter import KalmanFilter


def model(dt):
    """State [position, velocity]; the control input is acceleration."""
    F = np.array([[1, dt], [0, 1]])
    B = np.array([[dt**2 / 2], [dt]])
    return F, B


F, B = model(1.0)
kf = KalmanFilter(F=F, B=B, H=[[1, 0]], Q=0.1 * B @ B.T, R=9.0,
                  x0=[0, 0], P0=10 * np.eye(2))

# (time step, commanded acceleration, reading or None if the sensor dropped out)
log = [(1.0, 2.0, 1.4), (0.5, 2.0, 2.0), (1.5, 0.0, None), (1.0, -1.0, 11.5)]
for dt, u, z in log:
    F, B = model(dt)
    kf.predict(u=u, F=F, B=B, Q=0.1 * B @ B.T)
    if z is not None:
        kf.update(z)
    print(f"x = {kf.x.round(2)}, position std = {np.sqrt(kf.P[0, 0]):.2f}")
```

### 4. Fusing two sensors in 2D

```python
import numpy as np
from kalman_filter import KalmanFilter

dt, axes = 0.1, 2
# State [px, vx, py, vy]
F = np.kron(np.eye(axes), [[1, dt], [0, 1]])
G = np.kron(np.eye(axes), [[dt**2 / 2], [dt]])
H_position = np.kron(np.eye(axes), [[1, 0]])
H_velocity = np.kron(np.eye(axes), [[0, 1]])

kf = KalmanFilter(F=F, H=H_position, Q=G @ G.T, R=25 * np.eye(axes),
                  x0=np.zeros(4), P0=100 * np.eye(4))

rng = np.random.default_rng(0)
velocity = np.array([3.0, -1.0])
for k in range(1, 201):
    kf.predict()
    # Fast, accurate velocity sensor every step
    kf.update(velocity + rng.normal(0, 0.2, 2), H=H_velocity, R=0.04 * np.eye(2))
    # Slow, noisy position fix every tenth step
    if k % 10 == 0:
        kf.update(velocity * k * dt + rng.normal(0, 5, 2))

print("true     ", [60.0, 3.0, -20.0, -1.0])
print("estimate ", kf.x.round(1))
```

## The scripts in `examples/`

Run one with `python examples/<name>.py`, and add `--plot` to see graphs.

| Script | State | Shows |
|---|---|---|
| `01_weight_tracking` | weight | estimating a constant |
| `02_position_1d` | p | random walk |
| `03_position_velocity_1d` | p, v | inferring velocity |
| `04_position_velocity_acceleration_1d` | p, v, a | constant acceleration |
| `05_process_noise_1d` | p, v, a | random jerk as process noise |
| `06_process_noise_2d` | p, v, a × 2 | block matrices |
| `07_process_noise_3d` | p, v, a × 3 | 3D tracking |
| `08_control_input_1d` | p, v, a | control input and control noise |
| `09_control_input_2d` | p, v, a × 2 | the same in 2D |
| `10_control_input_3d` | p, v, a × 3 | the same in 3D |
| `11_projectile_2d` | p, v, a × 2 | estimating unknown gravity; a wide P0 |
| `12_projectile_3d` | p, v, a × 3 | the same in 3D |
| `13_projectile_3d_drag` | p, v, a × 3 | air resistance with the EKF |

In scripts 08–10 the state already contains acceleration, so the control input
is the commanded **jerk**. Noise on the command enters the filter through
Q = Qw + B Σu Bᵀ, where Qw is the outside disturbance and Σu the actuator error
covariance.

## Tuning and checking

* **R** can usually be measured: record the sensor while nothing moves and take
  the variance.
* **Q** is a judgement about how much the model can be wrong. Start small and
  raise it if the estimate lags behind real changes.
* A healthy filter has innovations `y` that average about zero, have covariance
  about `S`, and show no pattern over time.

## Nonlinear models: the extended Kalman filter

When the motion or the sensor is nonlinear,

$$\mathbf{x}_k = f(\mathbf{x}_{k-1}, \mathbf{u}_k) + \mathbf{w}_k,\qquad \mathbf{z}_k = h(\mathbf{x}_k) + \mathbf{v}_k$$

the Extended Kalman Filter (EKF) predicts the state with f and the measurement
with h, and uses their Jacobians (matrices of partial derivatives) wherever the
linear filter uses F and H. The gain and covariance equations are unchanged, so
`ExtendedKalmanFilter` inherits them from `KalmanFilter`.

```text
ekf = ExtendedKalmanFilter(f, F_jacobian, Q, R, x0, P0, H=None, h=None, H_jacobian=None)
ekf.predict(u=None, Q=None)   # f(x, u) and F_jacobian(x, u)
ekf.update(z, R=None)         # h(x) and H_jacobian(x), or H
```

Give `H` for a linear sensor, or both `h` and `H_jacobian` for a nonlinear one.
For example, estimating a position from the measured distance to a point 3 m to
the side of its path:

```python
import numpy as np
from kalman_filter import ExtendedKalmanFilter

ekf = ExtendedKalmanFilter(
    f=lambda x, u: x + 1.0,  # moves 1 m per step
    F_jacobian=lambda x, u: np.eye(1),
    h=lambda x: np.sqrt(x**2 + 9),
    H_jacobian=lambda x: x / np.sqrt(x**2 + 9),
    Q=0.01, R=0.04, x0=2, P0=4,
)

rng = np.random.default_rng(0)
for position in np.arange(5.0, 25.0):
    ekf.predict()
    ekf.update(np.hypot(position, 3) + rng.normal(0, 0.2))

print(f"true {position:.2f}, estimate {ekf.x[0]:.2f}")
assert abs(ekf.x[0] - position) < 0.5
```

[`examples/13_projectile_3d_drag.py`](../examples/13_projectile_3d_drag.py)
tracks a projectile with air resistance, where the acceleration depends on
|v| v.

The EKF is only an approximation. It can diverge if the initial estimate is far
off or the model curves sharply within the uncertainty. For strongly nonlinear
problems consider an Unscented Kalman Filter (sigma points) or a particle filter.
Measurements that wrap around, such as angles, need their innovation wrapped,
which this class does not do.

## Further reading

* [kalmanfilter.net](https://kalmanfilter.net/): Kalman filter explained through
  examples.
