import numpy as np
import pytest
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicSpline

from pyvtst.core.tension_spline import MAX_TENSION, TensionSpline

X = np.array([-1.0, -0.62, -0.4, -0.1, 0.05, 0.3, 0.45, 0.7, 1.0])
ROUGH = np.array([0.0, 0.3, 1.4, 1.1, 0.2, 0.9, 1.6, 0.4, 0.1])
FINE = np.linspace(-1.0, 1.0, 4001)


def test_nodes_are_exact():
    spline = TensionSpline(X, ROUGH)
    np.testing.assert_allclose(spline(X), ROUGH, rtol=0, atol=1e-13)


def test_smooth_at_the_nodes():
    spline = TensionSpline(X, ROUGH)
    for order in (1, 2):
        left = spline(X[1:-1] - 1e-9, order)
        right = spline(X[1:-1] + 1e-9, order)
        np.testing.assert_allclose(left, right, rtol=1e-6, atol=1e-6)


def test_derivatives_match_differences():
    spline = TensionSpline(X, ROUGH)
    x = 0.5 * (X[:-1] + X[1:])
    d = 1e-5
    np.testing.assert_allclose(
        spline(x, 1), (spline(x + d) - spline(x - d)) / (2 * d), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        spline(x, 2),
        (spline(x + d, 1) - spline(x - d, 1)) / (2 * d),
        rtol=1e-6,
        atol=1e-6,
    )


def test_straight_line():
    spline = TensionSpline(X, 0.3 - 0.7 * X)
    np.testing.assert_allclose(spline(FINE), 0.3 - 0.7 * FINE, rtol=0, atol=1e-12)


def test_monotonic_quadratic_is_reproduced():
    def f(x):
        return 1.0 + 3.0 * x + 0.8 * x**2

    spline = TensionSpline(X, f(X))
    assert np.all(spline.tensions == 0.0)
    np.testing.assert_allclose(spline(FINE), f(FINE), rtol=0, atol=1e-10)


def test_zero_tension_is_the_cubic_spline():
    spline = TensionSpline(X, ROUGH, tension=0.0)
    cubic = CubicSpline(
        X, ROUGH, bc_type=((1, spline.slopes[0]), (1, spline.slopes[-1]))
    )
    np.testing.assert_allclose(spline(FINE), cubic(FINE), rtol=0, atol=1e-12)


def test_large_tension_is_nearly_linear():
    spline = TensionSpline(X, ROUGH, tension=MAX_TENSION)
    np.testing.assert_allclose(spline(FINE), np.interp(FINE, X, ROUGH), atol=0.03)


@pytest.mark.parametrize("tension", [1e-7, 1e-3, 0.49, 0.51, 6.0, 40.0])
def test_interval_equation(tension):
    spline = TensionSpline(X, ROUGH, tension=tension)
    i = 3
    h = X[i + 1] - X[i]
    ends = spline(X[i : i + 2])
    slopes = spline.slopes[i : i + 2]
    k = (tension / h) ** 2

    def rhs(x, u):
        return np.vstack((u[1], u[2], u[3], k * u[2]))

    def bc(a, b):
        return np.array(
            [a[0] - ends[0], b[0] - ends[1], a[1] - slopes[0], b[1] - slopes[1]]
        )

    x = np.linspace(X[i], X[i + 1], 401)
    solution = solve_bvp(rhs, bc, x, np.zeros((4, x.size)), tol=1e-7, max_nodes=100000)
    assert solution.success
    np.testing.assert_allclose(spline(x), solution.sol(x)[0], rtol=0, atol=1e-7)


def test_monotonic_data_gives_a_monotonic_curve():
    y = np.array([0.0, 0.01, 0.02, 0.03, 0.9, 0.92, 0.94, 0.97, 1.0])
    spline = TensionSpline(X, y)
    values = spline(FINE)
    assert np.all(np.diff(values) >= -1e-12)
    assert np.min(values) >= -1e-12
    assert np.max(values) <= 1.0 + 1e-12
    assert spline.tensions.max() > 0.0


def test_no_extremum_between_the_nodes_of_a_step():
    y = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    values = TensionSpline(X, y)(FINE)
    # The stop rule of the iteration and the limit of the tension factor
    # leave an overshoot of less than 0.5 % of the step.
    assert np.min(values) >= -5e-3
    assert np.max(values) <= 1.0 + 5e-3


def test_convex_data_gives_a_convex_curve():
    spline = TensionSpline(X, np.exp(4.0 * X))
    assert np.min(spline(FINE, 2)) >= -1e-9


@pytest.mark.parametrize(
    ("x", "y"),
    [
        ([-1.0, 0.1, 1.0], [0.0, 1.0, 0.2]),
        ([-1.0, -0.2, 0.3, 1.0], [0.5, 0.7, 0.7, 0.1]),
        ([-1.0, -0.999999, 0.0, 0.999999, 1.0], [0.0, 1e-7, 0.3, 0.1, 0.1]),
        ([-1.0, 0.0, 1.0], [1e-6, -1e-6, 1e-6]),
        ([-1.0, 0.0, 0.5, 1.0], [1.0, -1.0, 1.0, -1.0]),
    ],
)
def test_edge_cases(x, y):
    spline = TensionSpline(x, y)
    assert np.all(np.isfinite(spline(np.linspace(-1.0, 1.0, 501))))
    np.testing.assert_allclose(spline(x), y, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("x", "y"),
    [([0.0, 1.0], [0.0, 1.0]), ([0.0, 0.0, 1.0], [1.0, 2.0, 3.0]), ([0, 1, 2], [0, 1])],
)
def test_invalid_nodes(x, y):
    with pytest.raises(ValueError, match=r"^x"):
        TensionSpline(x, y)
