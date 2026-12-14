from abc import ABC, abstractmethod

import numpy as np


class Source(ABC):
    """Base class for a finite collection of samples, addressed by position.

    A source only provides samples. Batching, shuffling, augmentations and the adapter
    are handled by :class:`~bayesflow.datasets.OfflineDataset`.

    Subclasses implement :meth:`__len__` and :meth:`get_batch`.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Number of samples."""
        ...

    @abstractmethod
    def get_batch(self, indices: np.ndarray) -> dict:
        """Return the samples at the given positions.

        Parameters
        ----------
        indices : np.ndarray
            Integer positions in ``[0, len(self))``, in any order.

        Returns
        -------
        dict
            Batch with leading dimension ``len(indices)``, in the order of ``indices``.
        """
        ...
