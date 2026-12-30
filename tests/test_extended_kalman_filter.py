import numpy as np
import pytest

from kalman_filter import ExtendedKalmanFilter, KalmanFilter

F = np.array([[1.0, 1.0], [0.0, 1.0]])
B = np.array([[0.5], [1.0]])
H = np.array([[1.0, 0.0]])


def linear_ekf(**overrides):
    args = dict(
        f=lambda x, u: F @ x + (0 if u is None else B @ np.atleast_1d(u)),
        F_jacobian=lambda x, u: F,
        H=H,
        Q=0.1 * np.eye(2),
        R=4,
        x0=[1, 2],
        P0=np.eye(2),
    )
    args.update(overrides)
    return ExtendedKalmanFilter(**args)


def square_ekf(**overrides):
    """Scalar model x' = x^2, measured as z = x^3."""
    args = dict(
        f=lambda x, u: x**2,
        F_jacobian=lambda x, u: 2 * x,
        h=lambda x: x**3,
        H_jacobian=lambda x: 3 * x**2,
        Q=0,
        R=1,
        x0=3,
        P0=1,
    )
    args.update(overrides)
    return ExtendedKalmanFilter(**args)


def test_is_a_kalman_filter():
    assert isinstance(linear_ekf(), KalmanFilter)


def test_equals_the_linear_filter_on_a_linear_model():
    ekf = linear_ekf()
    kf = KalmanFilter(
        F=F, B=B, H=H, Q=0.1 * np.eye(2), R=4, x0=[1, 2], P0=np.eye(2)
    )
    for k, z in enumerate([3.0, 5.5, 9.0, 13.0]):
        np.testing.assert_allclose(ekf.predict(u=k), kf.predict(u=k))
        np.testing.assert_allclose(ekf.update(z), kf.update(z))
        np.testing.assert_allclose(ekf.P, kf.P)


def test_predict_uses_f_and_the_jacobian_at_the_previous_estimate():
    ekf = square_ekf()
    np.testing.assert_allclose(ekf.predict(), [9])
    # Jacobian at x = 3 is 6, not 18 at the new x = 9
    np.testing.assert_allclose(ekf.P, [[36]])


def test_update_linearises_a_nonlinear_measurement():
    ekf = square_ekf(x0=2)
    ekf.update(9)
    np.testing.assert_allclose(ekf.y, [1])  # z - h(x) = 9 - 8
    np.testing.assert_allclose(ekf.S, [[145]])  # 12 * 1 * 12 + 1
    np.testing.assert_allclose(ekf.x, [2 + 12 / 145])


def test_Q_and_R_can_be_replaced_for_one_step():
    ekf = square_ekf()
    ekf.predict(Q=4)
    np.testing.assert_allclose(ekf.P, [[40]])
    ekf.update(729, R=10)
    np.testing.assert_allclose(ekf.S, [[243**2 * 40 + 10]])
    np.testing.assert_allclose(ekf.Q, [[0]])
    np.testing.assert_allclose(ekf.R, [[1]])


@pytest.mark.parametrize(
    "overrides",
    [
        dict(h=None, H_jacobian=None),  # no measurement model
        dict(H=1),  # both kinds
        dict(H_jacobian=None),  # half a nonlinear model
    ],
)
def test_needs_exactly_one_measurement_model(overrides):
    with pytest.raises(ValueError, match="H"):
        square_ekf(**overrides)


def test_rejects_wrongly_shaped_f_output():
    with pytest.raises(ValueError, match="f"):
        linear_ekf(f=lambda x, u: np.zeros(3)).predict()


def test_rejects_wrongly_shaped_jacobian():
    with pytest.raises(ValueError, match="F_jacobian"):
        linear_ekf(F_jacobian=lambda x, u: np.eye(3)).predict()
