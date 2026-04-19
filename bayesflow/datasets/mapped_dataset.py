from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from bayesflow.adapters import Adapter
from bayesflow.utils import tree_stack

from .finite_dataset import FiniteDataset
from .helpers import apply_augmentations


class MappedDataset(FiniteDataset):
    """Dataset backed by a finite index pool and a per-item construction function.

    Stores only the index pool; each sample is built on demand by calling
    ``map_fn(index)``. One epoch equals one full, shuffled pass over all indices,
    giving an honest count of unique items before repetition occurs.

    The right choice for finite data sources such as crops of stored time series
    or files on disk, where pre-materializing everything in RAM is impractical
    but the data is not truly generative.

    Parameters
    ----------
    indices : Sequence[Any]
        Finite sequence of index objects passed verbatim to ``map_fn``. May be
        integers, tuples, file paths, or any other type.
    map_fn : Callable[[Any], dict[str, np.ndarray]]
        Function mapping one index to one sample dict. Values must be NumPy arrays
        without a batch dimension; the batch dimension is added by stacking.
    batch_size : int
        Number of samples per batch.
    adapter : Adapter or None, optional
        Optional adapter applied to every batch after augmentations.
    augmentations : Callable or Mapping[str, Callable] or Sequence[Callable], optional
        Stochastic transforms applied to each batch before the adapter, typically used
        only during training.
    shuffle : bool, optional
        Whether to shuffle at initialisation and after each epoch. Default ``True``.
    drop_last : bool, optional
        Whether to drop the last batch if it contains fewer than ``batch_size`` samples.
        Default is ``False``.
    **kwargs
        Additional keyword arguments forwarded to :class:`keras.utils.PyDataset`.

    Examples
    --------
    Time-series crop dataset::

        all_indices = [(series_i, t) for series_i, (lo, hi) in enumerate(valid_ranges) for t in range(lo, hi + 1)]


        def make_sample(idx):
            series_i, t = idx
            return {"context": ctx, "forecast_target": target}


        dataset = MappedDataset(
            indices=all_indices,
            map_fn=make_sample,
            batch_size=64,
            adapter=adapter,
        )
    """

    def __init__(
        self,
        indices: Sequence[Any],
        map_fn: Callable[[Any], dict[str, np.ndarray]],
        batch_size: int,
        adapter: Adapter | None = None,
        *,
        augmentations: Callable | Mapping[str, Callable] | Sequence[Callable] = None,
        shuffle: bool = True,
        drop_last: bool = False,
        **kwargs,
    ):
        super().__init__(shuffle=shuffle, drop_last=drop_last, **kwargs)
        self._index_pool = list(indices)
        self.map_fn = map_fn
        self.batch_size = batch_size
        self.adapter = adapter
        self.augmentations = augmentations or []
        self.num_samples = len(self._index_pool)
        self._init_indices()

    def get_batch_by_sample_indices(self, positions: np.ndarray) -> dict:
        """Return a batch by calling ``map_fn`` for each position in the pool."""
        samples = [self.map_fn(self._index_pool[int(p)]) for p in positions]
        batch = tree_stack(samples)
        batch = apply_augmentations(batch, self.augmentations)
        if self.adapter is not None:
            batch = self.adapter(batch)
        return batch
