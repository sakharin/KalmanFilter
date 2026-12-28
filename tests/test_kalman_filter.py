import numpy as np
import pytest

from kalman_filter import KalmanFilter


def scalar_filter(**overrides):
    args = dict(F=1, H=1, Q=0, R=1, x0=0, P0=1)
    args.update(overrides)
    return KalmanFilter(**args)


def constant_velocity_filter(**overrides):
    args = dict(
        F=[[1, 1], [0, 1]],
        H=[[1, 0]],
        Q=np.zeros((2, 2)),
        R=4,
        x0=[0, 0],
        P0=np.eye(2),
    )
    args.update(overrides)
    return KalmanFilter(**args)


def test_initial_state_is_x0_and_P0():
    kf = constant_velocity_filter(x0=[3, 4])
    np.testing.assert_allclose(kf.x, [3, 4])
    np.testing.assert_allclose(kf.P, np.eye(2))


def test_predict_projects_state_and_covariance():
    kf = constant_velocity_filter(x0=[1, 2], Q=np.eye(2))
    x = kf.predict()
    np.testing.assert_allclose(x, [3, 2])
    # F P F^T + Q with P = I
    np.testing.assert_allclose(kf.P, [[3, 1], [1, 2]])


def test_predict_applies_control_input():
    kf = constant_velocity_filter(B=[[0.5], [1]])
    np.testing.assert_allclose(kf.predict(u=2), [1, 2])


def test_predict_without_u_treats_control_as_zero():
    kf = constant_velocity_filter(B=[[0.5], [1]], x0=[1, 2])
    np.testing.assert_allclose(kf.predict(), [3, 2])


def test_update_blends_prediction_and_measurement():
    kf = scalar_filter()
    x = kf.update(2)
    np.testing.assert_allclose(x, [1])
    np.testing.assert_allclose(kf.P, [[0.5]])


def test_update_exposes_innovation_and_gain():
    kf = scalar_filter(x0=1, P0=3)
    kf.update(5)
    np.testing.assert_allclose(kf.y, [4])
    np.testing.assert_allclose(kf.S, [[4]])
    np.testing.assert_allclose(kf.K, [[0.75]])


def test_noisier_sensor_gives_smaller_gain():
    precise, noisy = scalar_filter(R=0.1), scalar_filter(R=10)
    precise.update(1)
    noisy.update(1)
    assert noisy.K[0, 0] < precise.K[0, 0]


def test_static_scalar_estimate_is_the_sample_mean():
    z = [4.0, 6.0, 5.0, 9.0]
    kf = scalar_filter(P0=1e12)
    for value in z:
        kf.predict()
        kf.update(value)
    np.testing.assert_allclose(kf.x, [np.mean(z)], rtol=1e-9)
    np.testing.assert_allclose(kf.P, [[1 / len(z)]], rtol=1e-9)


def test_matches_batch_least_squares_without_process_noise():
    z = np.array([1.2, 2.9, 5.3, 6.8, 9.1, 11.0])
    t = np.arange(1, len(z) + 1)
    kf = constant_velocity_filter(P0=1e8 * np.eye(2))
    for value in z:
        kf.predict()
        kf.update(value)
    velocity, position0 = np.polyfit(t, z, 1)
    np.testing.assert_allclose(
        kf.x, [position0 + velocity * t[-1], velocity], rtol=1e-5
    )


def test_covariance_stays_symmetric():
    kf = constant_velocity_filter(Q=0.01 * np.eye(2))
    for value in range(200):
        kf.predict()
        kf.update(value)
        np.testing.assert_array_equal(kf.P, kf.P.T)


def test_per_step_matrices_override_the_defaults():
    kf = constant_velocity_filter(x0=[0, 1], B=[[0], [0]])
    kf.predict(u=1, F=[[1, 5], [0, 1]], B=[[1], [0]], Q=np.eye(2))
    np.testing.assert_allclose(kf.x, [6, 1])
    np.testing.assert_allclose(kf.P, [[27, 5], [5, 2]])
    # A velocity sensor for this step only
    kf.update(3, H=[[0, 1]], R=2)
    np.testing.assert_allclose(kf.y, [2])
    np.testing.assert_allclose(kf.S, [[4]])
    # The defaults are unchanged afterwards
    np.testing.assert_allclose(kf.F, [[1, 1], [0, 1]])
    np.testing.assert_allclose(kf.H, [[1, 0]])


def test_does_not_modify_caller_arrays():
    x0, P0 = np.array([1.0, 2.0]), np.eye(2)
    kf = constant_velocity_filter(x0=x0, P0=P0)
    kf.predict()
    kf.update(7)
    np.testing.assert_array_equal(x0, [1, 2])
    np.testing.assert_array_equal(P0, np.eye(2))


def test_returned_state_is_a_copy():
    kf = scalar_filter()
    x = kf.predict()
    x[0] = 99
    assert kf.x[0] == 0


@pytest.mark.parametrize(
    "name, value",
    [
        ("F", np.eye(3)),
        ("H", [[1, 0, 0]]),
        ("Q", np.eye(3)),
        ("R", np.eye(2)),
        ("P0", np.eye(3)),
        ("B", [[1], [1], [1]]),
    ],
)
def test_rejects_wrongly_shaped_matrix(name, value):
    with pytest.raises(ValueError, match=name):
        constant_velocity_filter(**{name: value})


def test_rejects_wrongly_shaped_measurement():
    with pytest.raises(ValueError, match="z"):
        constant_velocity_filter().update([1, 2])


def test_rejects_control_input_without_B():
    with pytest.raises(ValueError, match="B"):
        constant_velocity_filter().predict(u=1)


def test_rejects_wrongly_shaped_control_input():
    with pytest.raises(ValueError, match="u"):
        constant_velocity_filter(B=[[0.5], [1]]).predict(u=[1, 2])
