from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from bayesflow.adapters import Adapter
from bayesflow.utils import tree_stack

from .finite_dataset import FiniteDataset
from .helpers import apply_augmentations


class MappedDataset(FiniteDataset):
    """A dataset that builds each sample on demand from a pool of indices.

    Use it when many samples derive from a smaller stored source, such as overlapping
    windows of stored time series. One epoch maps every index once.

    Parameters
    ----------
    indices : Sequence or np.ndarray
        Pool of indices passed to ``map_fn``, e.g. integers, tuples, file paths or array rows.
    map_fn : Callable
        Function that returns one sample as a dictionary of arrays for one index.
        All samples must share keys and shapes, since they are stacked into batches.
        Keep it deterministic unless the randomness is part of the model.
    batch_size : int
        Number of samples per batch.
    adapter : Adapter or None, optional
        Optional adapter to transform the batch.
    augmentations : Callable or Mapping[str, Callable] or Sequence[Callable], optional
        Augmentations applied to each batch before the adapter, see :class:`OnlineDataset`.
    shuffle : bool, optional
        Whether to shuffle at initialization and after each epoch. Default is ``True``.
    drop_last : bool, optional
        Whether to drop the last batch if it contains fewer than ``batch_size`` samples.
        Default is ``False``.
    **kwargs
        Additional keyword arguments passed to the base ``PyDataset``.

    Examples
    --------
    Forecasting windows from stored time series::

        series = [np.random.normal(size=500) for _ in range(3)]
        P, Q = 48, 12
        indices = np.array([(i, t) for i, s in enumerate(series) for t in range(P, len(s) - Q + 1)], dtype="int32")


        def make_window(index):
            i, t = index
            return {"context": series[i][t - P : t, None], "target": series[i][t : t + Q]}


        dataset = MappedDataset(indices, make_window, batch_size=64)
    """

    def __init__(
        self,
        indices: Sequence[Any] | np.ndarray,
        map_fn: Callable[[Any], dict[str, np.ndarray]],
        batch_size: int,
        adapter: Adapter | None = None,
        *,
        augmentations: Callable | Mapping[str, Callable] | Sequence[Callable] = None,
        shuffle: bool = True,
        drop_last: bool = False,
        **kwargs,
    ):
        self._index_pool = indices if hasattr(indices, "__getitem__") else list(indices)
        super().__init__(len(self._index_pool), batch_size, shuffle=shuffle, drop_last=drop_last, **kwargs)
        self.map_fn = map_fn
        self.adapter = adapter
        self.augmentations = augmentations or []

    def get_batch_by_sample_indices(self, indices: np.ndarray) -> dict:
        """Return a batch by calling ``map_fn`` on the pool entries at ``indices``."""
        samples = [self.map_fn(self._index_pool[int(i)]) for i in indices]
        batch = tree_stack(samples)
        batch = apply_augmentations(batch, self.augmentations)
        if self.adapter is not None:
            batch = self.adapter(batch)
        return batch
