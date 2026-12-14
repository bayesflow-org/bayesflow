from collections.abc import Mapping

import keras
import numpy as np

from bayesflow.utils import logging

from .source import Source


class MemorySource(Source):
    """Samples stored as arrays, indexed along the first axis.

    Batches are gathered with a vectorized ``take``. NumPy arrays and backend tensors are
    indexed, all other values are passed through unchanged.
    :class:`~bayesflow.datasets.OfflineDataset` wraps a plain sample dictionary in this class.

    Parameters
    ----------
    data : Mapping[str, np.ndarray]
        Arrays whose first axis indexes samples.
    num_samples : int, optional
        Number of samples. Inferred from ``data`` when ``None``.
    """

    def __init__(self, data: Mapping[str, np.ndarray], num_samples: int | None = None):
        if num_samples is None:
            num_samples = self._get_num_samples_from_data(data)
            logging.debug(f"Automatically determined {num_samples} samples in data.")

        self.data = data
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def get_batch(self, indices: np.ndarray) -> dict:
        batch = {}
        for key, value in self.data.items():
            if isinstance(value, np.ndarray):
                batch[key] = np.take(value, indices, axis=0)
            elif keras.ops.is_tensor(value):
                batch[key] = keras.ops.take(value, indices, axis=0)
            else:
                batch[key] = value
        return batch

    @staticmethod
    def _get_num_samples_from_data(data: Mapping) -> int:
        for value in data.values():
            if hasattr(value, "shape") and len(value.shape) > 1:
                return value.shape[0]
        raise ValueError("Could not determine number of samples from data. Please pass it manually.")
