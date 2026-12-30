"""General purpose linear and extended Kalman filters.

System model at discrete time step k::

    x_k = F_k x_{k-1} + B_k u_k + w_k,    w_k ~ N(0, Q_k)
    z_k = H_k x_k + v_k,                  v_k ~ N(0, R_k)

``KalmanFilter`` handles this linear model. ``ExtendedKalmanFilter`` handles
nonlinear ones. Both keep only the state estimate ``x`` and its covariance ``P``.
"""

import numpy as np


def _matrix(value, name, shape):
    """Return ``value`` as a float matrix of ``shape``; ``None`` means any size."""
    matrix = np.atleast_2d(np.array(value, dtype=float))
    if matrix.ndim != 2 or any(
        want is not None and got != want for got, want in zip(matrix.shape, shape)
    ):
        raise ValueError(f"{name} must have shape {shape}, got {matrix.shape}")
    return matrix


def _vector(value, name, size):
    """Return ``value`` (scalar, 1-D or column) as a float vector of ``size``."""
    vector = np.array(value, dtype=float)
    if vector.ndim == 2 and vector.shape[1] == 1:
        vector = vector[:, 0]
    vector = np.atleast_1d(vector)
    if vector.ndim != 1 or (size is not None and vector.size != size):
        raise ValueError(f"{name} must have {size} elements, got shape {vector.shape}")
    return vector


class KalmanFilter:
    """Linear Kalman filter with state size n, measurement size m, control size l.

    Parameters
    ----------
    F : (n, n) state transition matrix.
    H : (m, n) observation matrix.
    Q : (n, n) process noise covariance.
    R : (m, m) measurement noise covariance.
    x0 : (n,) initial state estimate.
    P0 : (n, n) initial estimate covariance.
    B : (n, l) control input matrix, optional.

    Scalars are accepted wherever the size is 1.

    Attributes
    ----------
    x, P : current state estimate and covariance.
    y, S, K : innovation, innovation covariance and Kalman gain from the last
        ``update``; ``None`` before the first one.
    """

    def __init__(self, F, H, Q, R, x0, P0, B=None):
        self._init_estimate(x0, P0, Q)
        n = self.x.size
        self.F = _matrix(F, "F", (n, n))
        self.H = _matrix(H, "H", (None, n))
        m = self.H.shape[0]
        self.R = _matrix(R, "R", (m, m))
        self.B = None if B is None else _matrix(B, "B", (n, None))

    def _init_estimate(self, x0, P0, Q):
        self.x = _vector(x0, "x0", None)
        n = self.x.size
        self.P = _matrix(P0, "P0", (n, n))
        self.Q = _matrix(Q, "Q", (n, n))
        self.y = self.S = self.K = None

    def predict(self, u=None, F=None, B=None, Q=None):
        """Time update. Returns the predicted state x_{k|k-1}.

        ``u`` is the control input; omit it for no control. ``F``, ``B`` and
        ``Q`` replace the stored matrices for this step only, for systems that
        vary with time (for example an irregular sample interval).
        """
        n = self.x.size
        F = self.F if F is None else _matrix(F, "F", (n, n))
        Q = self.Q if Q is None else _matrix(Q, "Q", (n, n))
        B = self.B if B is None else _matrix(B, "B", (n, None))

        x = F @ self.x
        if u is not None:
            if B is None:
                raise ValueError("u was given but the filter has no B matrix")
            x = x + B @ _vector(u, "u", B.shape[1])

        return self._project(x, F, Q)

    def _project(self, x, F, Q):
        """Store the predicted state and propagate the covariance through F."""
        self.x = x
        self.P = F @ self.P @ F.T + Q
        return self.x.copy()

    def update(self, z, H=None, R=None):
        """Measurement update. Returns the updated state x_{k|k}.

        ``H`` and ``R`` replace the stored matrices for this step only, for
        example to fuse sensors that report at different times. If there is no
        measurement at a step, call ``predict`` and skip ``update``.
        """
        n = self.x.size
        H = self.H if H is None else _matrix(H, "H", (None, n))
        m = H.shape[0]
        R = self.R if R is None else _matrix(R, "R", (m, m))
        z = _vector(z, "z", m)

        return self._correct(z - H @ self.x, H, R)

    def _correct(self, y, H, R):
        """Blend the innovation y into the predicted state."""
        n = self.x.size
        self.y = y
        self.S = H @ self.P @ H.T + R
        # K = P H^T S^-1, solved without forming the inverse (S is symmetric)
        self.K = np.linalg.solve(self.S, H @ self.P).T
        self.x = self.x + self.K @ self.y
        # Joseph form of P = (I - K H) P. Both are equal for this gain, but the
        # short form loses precision when P is large compared with R.
        A = np.eye(n) - self.K @ H
        P = A @ self.P @ A.T + self.K @ R @ self.K.T
        # Rounding slowly breaks symmetry; restore it
        self.P = (P + P.T) / 2
        return self.x.copy()


class ExtendedKalmanFilter(KalmanFilter):
    """Kalman filter for nonlinear models, linearised at each step.

    System model::

        x_k = f(x_{k-1}, u_k) + w_k
        z_k = h(x_k) + v_k

    The state is predicted with ``f`` and the measurement with ``h``. The
    covariance uses their Jacobians in place of F and H.

    Parameters
    ----------
    f : callable ``f(x, u) -> (n,)``. ``u`` is ``None`` if there is no control.
    F_jacobian : callable ``F_jacobian(x, u) -> (n, n)``, the derivative of
        ``f`` with respect to ``x``.
    Q, R, x0, P0 : as for ``KalmanFilter``.
    H : (m, n) observation matrix, for a linear measurement.
    h, H_jacobian : callables ``h(x) -> (m,)`` and ``H_jacobian(x) -> (m, n)``,
        for a nonlinear measurement. Give either ``H`` or both of these.

    Innovations are plain differences ``z - h(x)``, so angle measurements that
    wrap around at +-pi are not handled.
    """

    def __init__(
        self, f, F_jacobian, Q, R, x0, P0, H=None, h=None, H_jacobian=None
    ):
        linear = H is not None and h is None and H_jacobian is None
        nonlinear = H is None and h is not None and H_jacobian is not None
        if not (linear or nonlinear):
            raise ValueError("give either H, or both h and H_jacobian")

        self._init_estimate(x0, P0, Q)
        n = self.x.size
        self.f, self.F_jacobian = f, F_jacobian
        self.h, self.H_jacobian = h, H_jacobian
        self.H = None if H is None else _matrix(H, "H", (None, n))
        m = None if H is None else self.H.shape[0]
        self.R = _matrix(R, "R", (m, m))
        if self.R.shape[0] != self.R.shape[1]:
            raise ValueError(f"R must be square, got {self.R.shape}")

    def predict(self, u=None, Q=None):
        """Time update. Returns the predicted state x_{k|k-1}."""
        n = self.x.size
        Q = self.Q if Q is None else _matrix(Q, "Q", (n, n))
        # Linearise at the previous estimate, before it is replaced
        F = _matrix(self.F_jacobian(self.x.copy(), u), "F_jacobian", (n, n))
        x = _vector(self.f(self.x.copy(), u), "f(x, u)", n)
        return self._project(x, F, Q)

    def update(self, z, R=None):
        """Measurement update. Returns the updated state x_{k|k}."""
        n = self.x.size
        m = self.R.shape[0]
        R = self.R if R is None else _matrix(R, "R", (m, m))
        z = _vector(z, "z", m)

        if self.H is None:
            H = _matrix(self.H_jacobian(self.x.copy()), "H_jacobian", (m, n))
            expected = _vector(self.h(self.x.copy()), "h(x)", m)
        else:
            H, expected = self.H, self.H @ self.x
        return self._correct(z - expected, H, R)
