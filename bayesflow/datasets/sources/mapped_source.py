from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from bayesflow.utils import tree_stack

from .source import Source


class MappedSource(Source):
    """Samples built on demand from a pool of indices.

    Use it when many samples derive from a smaller stored source, such as overlapping
    windows of stored time series. Each sample is ``map_fn(indices[i])``.

    Parameters
    ----------
    indices : Sequence or np.ndarray
        Pool of indices passed to ``map_fn``, e.g. integers, tuples, file paths or array rows.
    map_fn : Callable
        Function that returns one sample as a dictionary of arrays for one index.
        All samples must share keys and shapes, since they are stacked into batches.
        Keep it deterministic unless the randomness is part of the model.

    Examples
    --------
    Forecasting windows from stored time series::

        series = [np.random.normal(size=500) for _ in range(3)]
        P, Q = 48, 12
        indices = np.array([(i, t) for i, s in enumerate(series) for t in range(P, len(s) - Q + 1)], dtype="int32")


        def make_window(index):
            i, t = index
            return {"context": series[i][t - P : t, None], "target": series[i][t : t + Q]}


        dataset = OfflineDataset(MappedSource(indices, make_window), batch_size=64)
    """

    def __init__(self, indices: Sequence[Any] | np.ndarray, map_fn: Callable[[Any], dict[str, np.ndarray]]):
        self.indices = indices if hasattr(indices, "__getitem__") else list(indices)
        self.map_fn = map_fn

    def __len__(self) -> int:
        return len(self.indices)

    def get_batch(self, indices: np.ndarray) -> dict:
        return tree_stack([self.map_fn(self.indices[int(i)]) for i in indices])
