import numpy as np
import keras
import pytest
from bayesflow.utils import integrate, integrate_stochastic, DETERMINISTIC_METHODS


TOLERANCE_ADAPTIVE = 1e-6  # Adaptive solvers should be very accurate.
TOLERANCE_EULER = 1e-3  # Euler with fixed steps requires a larger tolerance

# tolerances for SDE tests
TOL_MEAN = 5e-2
TOL_VAR = 5e-2


@pytest.mark.parametrize("method", DETERMINISTIC_METHODS)
def test_scheduled_integration(method):
    def fn(t, x):
        return {"x": t**2}

    def analytical_result(t):
        return (t**3) / 3.0

    steps = keras.ops.arange(0.0, 1.0 + 1e-6, 0.01)
    result = integrate(fn, {"x": 0.0}, steps=steps, method=method)["x"]
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(result),
        keras.ops.convert_to_numpy(analytical_result(steps[-1])),
        atol=1e-1,
        rtol=1e-1,
    )


def test_scipy_integration():
    def fn(t, x):
        return {"x": keras.ops.exp(t)}

    start_time = -1.0
    stop_time = 1.0
    exact_result = keras.ops.exp(stop_time) - keras.ops.exp(start_time)
    result = integrate(
        fn,
        {"x": 0.0},
        start_time=start_time,
        stop_time=stop_time,
        steps="adaptive",
        method="scipy",
        scipy_kwargs={"atol": 1e-6, "rtol": 1e-6},
    )["x"]
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(exact_result), keras.ops.convert_to_numpy(result), atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize(
    "method, atol", [("euler", TOLERANCE_EULER), ("rk45", TOLERANCE_ADAPTIVE), ("tsit5", TOLERANCE_ADAPTIVE)]
)
def test_analytical_integration(method, atol):
    def fn(t, x):
        return {"x": keras.ops.convert_to_tensor([2.0 * t])}

    initial_state = {"x": keras.ops.convert_to_tensor([1.0])}
    T_final = 1.0
    num_steps = 100
    analytical_result = 1.0 + T_final**2

    result = integrate(fn, initial_state, start_time=0.0, stop_time=T_final, steps=num_steps, method=method)["x"]
    if method == "euler":
        result_adaptive = result
    else:
        result_adaptive = integrate(
            fn, initial_state, start_time=0.0, stop_time=T_final, steps="adaptive", method=method, max_steps=1_000
        )["x"]

    np.testing.assert_allclose(keras.ops.convert_to_numpy(result), analytical_result, atol=atol, rtol=0.1)
    np.testing.assert_allclose(keras.ops.convert_to_numpy(result_adaptive), analytical_result, atol=atol, rtol=0.1)


def test_adaptive_integration_low_precision_matmul(caplog):
    """GPUs run float32 matmuls in TF32 by default (e.g. JAX on Ampere), which adds rounding noise to the
    velocity. In a large batch, samples with near-zero components get a tolerance close to atol."""
    import logging
    import re

    from scipy.linalg import expm

    a = np.array([[-0.5, 1.0], [-1.0, -0.5]], dtype="float32")
    x0 = np.random.default_rng(0).normal(size=(512, 2)).astype("float32")
    exact = x0 @ expm(a)
    a_tensor = keras.ops.convert_to_tensor(a)

    def velocity(x):
        def round_(y):
            # Emulating GPU precision loss
            return keras.ops.cast(keras.ops.cast(y, "float16"), "float32")

        return keras.ops.matmul(round_(x), round_(a_tensor))

    def fn(t, x):
        return {"x": velocity(x)}

    def fn_density(t, x):
        return {"x": velocity(x), "trace": keras.ops.full_like(x[..., :1], float(np.trace(a)))}

    # default
    kwargs = dict(start_time=0.0, stop_time=1.0, steps="adaptive", method="tsit5")

    caplog.set_level(logging.DEBUG, logger="bayesflow")
    x = integrate(fn, {"x": keras.ops.convert_to_tensor(x0)}, **kwargs)["x"]
    steps = [float(s) for s in re.findall(r"after ([\d.]+) steps", caplog.text)]
    # the step count is only logged eagerly; TensorFlow traces the solver
    if keras.config.backend() != "tensorflow":
        assert steps and steps[-1] <= 60, f"adaptive integration took {steps} steps"

    state = {"x": keras.ops.convert_to_tensor(x0), "trace": keras.ops.zeros((512, 1))}
    state = integrate(fn_density, state, **kwargs)

    # the rounding noise alone limits the accuracy to ~1e-3
    np.testing.assert_allclose(keras.ops.convert_to_numpy(x), exact, atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(keras.ops.convert_to_numpy(state["x"]), exact, atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(keras.ops.convert_to_numpy(state["trace"]), np.trace(a), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "method, atol", [("euler", TOLERANCE_EULER), ("rk45", TOLERANCE_ADAPTIVE), ("tsit5", TOLERANCE_ADAPTIVE)]
)
def test_analytical_backward_integration(method, atol):
    T_final = 1.0

    def fn(t, x):
        return {"x": keras.ops.convert_to_tensor([2.0 * t])}

    num_steps = 100
    analytical_result = 1.0
    initial_state = {"x": keras.ops.convert_to_tensor([1.0 + T_final**2])}

    result = integrate(fn, initial_state, start_time=T_final, stop_time=0.0, steps=num_steps, method=method)["x"]
    if method == "euler":
        result_adaptive = result
    else:
        result_adaptive = integrate(
            fn, initial_state, start_time=T_final, stop_time=0.0, steps="adaptive", method=method, max_steps=1_000
        )["x"]

    np.testing.assert_allclose(keras.ops.convert_to_numpy(result), analytical_result, atol=atol, rtol=0.1)
    np.testing.assert_allclose(keras.ops.convert_to_numpy(result_adaptive), analytical_result, atol=atol, rtol=0.1)


@pytest.fixture
def float64():
    floatx = keras.config.floatx()
    keras.config.set_floatx("float64")
    if keras.config.backend() == "jax":
        import jax

        x64 = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)
    yield
    keras.config.set_floatx(floatx)
    if keras.config.backend() == "jax":
        jax.config.update("jax_enable_x64", x64)


@pytest.mark.cpu_fallback_on_mps
@pytest.mark.parametrize("method", ["rk45", "tsit5"])
def test_fifth_order_step_is_exact_for_quartic(method, float64):
    """A 5th-order step solves x' = 1, y' = 5 x^4 exactly. The stages get x from the rows of the Butcher
    tableau, so this checks the tableau to float64 precision."""

    def fn(t, x, y):
        return {"x": keras.ops.ones_like(x), "y": 5.0 * x**4}

    state = {"x": keras.ops.zeros(1), "y": keras.ops.zeros(1)}
    result = integrate(fn, state, start_time=0.0, stop_time=1.0, steps=1, method=method)["y"]
    assert keras.ops.dtype(result) == "float64"
    np.testing.assert_allclose(keras.ops.convert_to_numpy(result), 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "method,use_adapt",
    [
        ("euler_maruyama", False),
        pytest.param("euler_maruyama", True, marks=pytest.mark.skip_on_mps),
        ("sea", False),
        ("shark", False),
        ("two_step_adaptive", False),
        ("two_step_adaptive", True),
    ],
)
def test_forward_additive_ou_weak_means_and_vars(method, use_adapt):
    """
    Ornstein-Uhlenbeck with additive noise, integrated FORWARD in time.
    This serves as a sanity check that forward integration still works correctly.

    Forward SDE:
        dX = a X dt + sigma dW

    Exact at time T starting from X(0) = x_0:
        E[X(T)] = x_0 * exp(a T)
        Var[X(T)] = sigma^2 * (exp(2 a T) - 1) / (2 a)
    """
    # SDE parameters
    a = -1.0
    sigma = 0.5
    x_0 = 1.2  # initial condition at time 0
    T = 1.0

    N = 10000
    seed = keras.random.SeedGenerator(42)

    def drift_fn(t, x):
        return {"x": a * x}

    def diffusion_fn(t, x):
        return {"x": keras.ops.convert_to_tensor([sigma])}

    initial_state = {"x": keras.ops.ones((N,)) * x_0}
    steps = 200 if not use_adapt else "adaptive"

    # Expected mean and variance at t=T
    exp_mean = x_0 * np.exp(a * T)
    exp_var = sigma**2 * (np.exp(2.0 * a * T) - 1.0) / (2.0 * a)

    out = integrate_stochastic(
        drift_fn=drift_fn,
        diffusion_fn=diffusion_fn,
        state=initial_state,
        start_time=0.0,
        stop_time=T,
        steps=steps,
        seed=seed,
        method=method,
    )

    x_T = keras.ops.convert_to_numpy(out["x"])
    emp_mean = float(x_T.mean())
    emp_var = float(x_T.var())

    np.testing.assert_allclose(emp_mean, exp_mean, atol=TOL_MEAN)
    np.testing.assert_allclose(emp_var, exp_var, atol=TOL_VAR)


@pytest.mark.parametrize(
    "method,use_adapt",
    [
        ("euler_maruyama", False),
        pytest.param("euler_maruyama", True, marks=pytest.mark.skip_on_mps),
        ("sea", False),
        ("shark", False),
        ("two_step_adaptive", False),
        ("two_step_adaptive", True),
    ],
)
def test_backward_additive_ou_weak_means_and_vars(method, use_adapt):
    """
    Ornstein-Uhlenbeck with additive noise, integrated BACKWARD in time.

    When integrating from t=T back to t=0 with initial condition X(T) = x_T,
    we get X(0) which should satisfy:
        E[X(0)] = x_T * exp(-a T)  (-a because we go backward)
        Var[X(0)] = sigma^2 * (exp(-2 a T) - 1) / (-2 a)

    We verify weak accuracy by matching empirical mean and variance.
    """
    # SDE parameters
    a = -1.0
    sigma = 0.5
    x_T = 1.2  # initial condition at time T
    T = 1.0

    N = 10000
    seed = keras.random.SeedGenerator(42)

    def drift_fn(t, x):
        return {"x": a * x}

    def diffusion_fn(t, x):
        # additive noise, independent of state
        return {"x": keras.ops.convert_to_tensor([sigma])}

    # Start at time T with value x_T
    initial_state = {"x": keras.ops.ones((N,)) * x_T}
    steps = 200 if not use_adapt else "adaptive"
    # Expected mean and variance at t=0 after integrating backward from t=T
    # For backward integration, the effective drift coefficient changes sign
    exp_mean = x_T * np.exp(-a * T)
    exp_var = sigma**2 * (np.exp(-2.0 * a * T) - 1.0) / (-2.0 * a)

    out = integrate_stochastic(
        drift_fn=drift_fn,
        diffusion_fn=diffusion_fn,
        state=initial_state,
        start_time=T,
        stop_time=0.0,
        steps=steps,
        seed=seed,
        method=method,
    )

    x_0 = keras.ops.convert_to_numpy(out["x"])
    emp_mean = float(x_0.mean())
    emp_var = float(x_0.var())

    np.testing.assert_allclose(emp_mean, exp_mean, atol=TOL_MEAN)
    np.testing.assert_allclose(emp_var, exp_var, atol=TOL_VAR)


@pytest.mark.parametrize(
    "method,use_adapt",
    [
        ("euler_maruyama", False),
        pytest.param("euler_maruyama", True, marks=pytest.mark.skip_on_mps),
        ("sea", False),
        ("shark", False),
        ("two_step_adaptive", False),
        ("two_step_adaptive", True),
    ],
)
def test_zero_noise_reduces_to_deterministic(method, use_adapt):
    """
    With zero diffusion the SDE reduces to the ODE
        dX = a X dt
    """
    a = 0.7
    x0 = 0.9
    T = 1.25
    steps = 200 if not use_adapt else "adaptive"
    seed = keras.random.SeedGenerator(0)

    def drift_fn(t, x):
        return {"x": a * x}

    def diffusion_fn(t, x):
        # identically zero diffusion
        return {"x": keras.ops.convert_to_tensor([0.0])}

    initial_state = {"x": keras.ops.ones((256,)) * x0}
    out = integrate_stochastic(
        drift_fn=drift_fn,
        diffusion_fn=diffusion_fn,
        state=initial_state,
        start_time=0.0,
        stop_time=T,
        steps=steps,
        seed=seed,
        method=method,
        max_steps=1_000,
    )["x"]

    exact = x0 * np.exp(a * T)
    np.testing.assert_allclose(keras.ops.convert_to_numpy(out).mean(), exact, atol=1e-3, rtol=0.1)


@pytest.mark.parametrize("start_time, stop_time", [(1.0, 0.0), (0.2, 0.8)])
def test_glass_flow_matching_sampler_returns_finite_state(start_time, stop_time):
    def drift_fn(t, x):
        return {"x": keras.ops.ones_like(x)}

    initial_state = {"x": keras.ops.zeros((16, 3))}

    out = integrate_stochastic(
        drift_fn=drift_fn,
        diffusion_fn=None,
        state=initial_state,
        start_time=start_time,
        stop_time=stop_time,
        steps=3,
        seed=keras.random.SeedGenerator(0),
        method="glass",
        noise_schedule="flow_matching",
        inner_steps=3,
    )["x"]

    assert keras.ops.shape(out) == keras.ops.shape(initial_state["x"])
    assert np.isfinite(keras.ops.convert_to_numpy(out)).all()


@pytest.mark.parametrize("steps", [500])
@pytest.mark.skip_on_mps
def test_langevin_gaussian_sampling(steps):
    """
    Test annealed Langevin dynamics on a 1D Gaussian target.

    Target distribution: N(mu, sigma^2), with score
        ∇_x log p(x) = -(x - mu) / sigma^2

    We verify that the empirical mean and variance after Langevin sampling
    match the target within a loose tolerance (to allow for Monte Carlo noise).
    """
    # target parameters
    mu = 0.3
    sigma = 0.7

    # number of particles
    N = 20000
    start_time = 0.0
    stop_time = 1.0

    # tolerances for mean and variance
    tol_mean = 5e-2
    tol_var = 5e-2

    # initial state: broad Gaussian, independent of target
    seed = keras.random.SeedGenerator(42)
    x0 = keras.random.normal((N,), dtype="float32", seed=seed)
    initial_state = {"x": x0}

    # simple dummy noise schedule: constant alpha
    class DummyNoiseSchedule:
        def log_snr(self, t, training=False):
            return keras.ops.zeros_like(t)

        def get_alpha_sigma(self, log_snr_t):
            alpha_t = keras.ops.ones_like(log_snr_t)
            sigma_t = keras.ops.ones_like(log_snr_t)
            return alpha_t, sigma_t

    noise_schedule = DummyNoiseSchedule()

    # score of the target Gaussian
    def score_fn(t, x):
        s = -(x - mu) / (sigma**2)
        return {"x": s}

    # run Langevin
    final_state = integrate_stochastic(
        drift_fn=None,
        diffusion_fn=None,
        score_fn=score_fn,
        noise_schedule=noise_schedule,
        state=initial_state,
        start_time=start_time,
        stop_time=stop_time,
        steps=steps,
        seed=seed,
        method="langevin",
        max_steps=1_000,
        corrector_steps=1,
    )

    xT = keras.ops.convert_to_numpy(final_state["x"])
    emp_mean = float(xT.mean())
    emp_var = float(xT.var())

    exp_mean = mu
    exp_var = sigma**2

    np.testing.assert_allclose(emp_mean, exp_mean, atol=tol_mean, rtol=0.1)
    np.testing.assert_allclose(emp_var, exp_var, atol=tol_var, rtol=0.1)
