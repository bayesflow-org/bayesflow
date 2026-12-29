from contextlib import nullcontext

import keras
import numpy as np
import pytest

from bayesflow import Adapter
from bayesflow.networks import SpaceTimeTransformer


@pytest.fixture(autouse=True)
def random_seed():
    # This test initializes weights from a local NumPy generator.
    return None


def _moving_squares(rows):
    examples = [(row, distance, duration) for row in rows for distance in (1, 2) for duration in (1, 2)]
    frames = np.zeros((len(examples), 3, 8, 8, 1), dtype="float32")
    times = np.empty((len(examples), 3, 1), dtype="float32")
    log_speeds = np.empty((len(examples), 1), dtype="float32")

    steps = np.array([0, 1, 3])
    for i, (row, distance, duration) in enumerate(examples):
        for step, col in enumerate(distance * steps):
            frames[i, step, row : row + 2, col : col + 2, 0] = 1
        times[i, :, 0] = duration * steps / 3
        # The total distance is 3 * distance pixels, so speed is in units of 3 pixels per unit time.
        log_speeds[i, 0] = np.log2(distance / duration)

    adapter = (
        Adapter()
        .broadcast("times", to="frames", expand=(2, 3))
        .concatenate(["frames", "times"], into="summary_variables")
    )
    return adapter({"frames": frames, "times": times})["summary_variables"], log_speeds


def test_learns_speed_from_irregularly_sampled_moving_squares():
    # Every image sequence has two possible speeds, and every sampling schedule
    # has two possible distances. Either input alone has a best-case MSE of 0.25.
    train_x, train_y = _moving_squares(rows=(0, 2, 4, 6))
    test_x, test_y = _moving_squares(rows=(1, 3, 5))

    network = SpaceTimeTransformer(
        summary_dim=1,
        embed_dims=(8,),
        num_heads=(2,),
        dropout=0.0,
        expansion_factor=2.0,
        gate_ffn=False,
        kernel_initializer="zeros",
        layer_norm=False,
        use_bias=True,
        patch_size=4,
        temporal_kernel_size=1,
        time_axis=-1,
        flash_attention=False,
    )
    model = keras.Sequential([network])
    model(train_x)
    # Use the same initial weights across backends, including in Time2Vec.
    rng = np.random.default_rng(42)
    for weight in model.trainable_weights:
        weight.assign(rng.normal(scale=0.2, size=weight.shape).astype("float32"))

    backend = keras.config.backend()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.003), loss="mse", jit_compile=backend == "jax")
    gradient_context = nullcontext()
    if backend == "torch":
        import torch

        gradient_context = torch.enable_grad()
    with gradient_context:
        for _ in range(120):
            model.train_on_batch(train_x, train_y)

    predicted = keras.ops.convert_to_numpy(model(test_x, training=False))
    assert np.mean((predicted - test_y) ** 2) < 0.15
