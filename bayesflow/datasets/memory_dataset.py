from collections.abc import Callable, Mapping, Sequence

import keras
import numpy as np

from bayesflow.adapters import Adapter
from bayesflow.utils import logging

from .finite_dataset import FiniteDataset
from .helpers import apply_augmentations


class MemoryDataset(FiniteDataset):
    """Dataset backed by in-memory NumPy arrays.

    Batch access uses vectorized ``np.take``. Suitable when the full dataset fits in RAM.
    For data that cannot be held in memory, see :class:`~bayesflow.datasets.MappedDataset`.

    Parameters
    ----------
    data : Mapping[str, np.ndarray]
        Pre-simulated data where each key maps to an array whose first axis indexes samples.
    batch_size : int
        Number of samples per batch.
    adapter : Adapter or None
        Optional adapter applied to every batch.
    num_samples : int, optional
        Number of samples. Inferred from ``data`` when ``None``.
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
    """

    def __init__(
        self,
        data: Mapping[str, np.ndarray],
        batch_size: int,
        adapter: Adapter | None,
        num_samples: int | None = None,
        *,
        augmentations: Callable | Mapping[str, Callable] | Sequence[Callable] | None = None,
        shuffle: bool = True,
        drop_last: bool = False,
        **kwargs,
    ):
        if num_samples is None:
            num_samples = self._get_num_samples_from_data(data)
            logging.debug(f"Automatically determined {num_samples} samples in data.")

        super().__init__(num_samples, batch_size, shuffle=shuffle, drop_last=drop_last, **kwargs)
        self.data = data
        self.adapter = adapter
        self.augmentations = augmentations or []

    def get_batch_by_sample_indices(self, indices: np.ndarray) -> dict:
        """Return a batch for explicit sample indices via vectorized ``np.take``."""
        batch = {}
        for key, value in self.data.items():
            if isinstance(value, np.ndarray):
                batch[key] = np.take(value, indices, axis=0)
            elif keras.ops.is_tensor(value):
                batch[key] = keras.ops.take(value, indices, axis=0)
            else:
                batch[key] = value

        batch = apply_augmentations(batch, self.augmentations)
        if self.adapter is not None:
            batch = self.adapter(batch)
        return batch

    @staticmethod
    def _get_num_samples_from_data(data: Mapping) -> int:
        for value in data.values():
            if hasattr(value, "shape") and len(value.shape) > 1:
                return value.shape[0]
        raise ValueError("Could not determine number of samples from data. Please pass it manually.")
