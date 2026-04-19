from abc import ABC, abstractmethod

import numpy as np
import keras


class FiniteDataset(keras.utils.PyDataset, ABC):
    """Abstract base for datasets with a finite, shuffled sample pool.

    One epoch equals one full pass over all ``num_samples`` items. Contrasts with
    :class:`~bayesflow.datasets.OnlineDataset`, which is generative with no finite pool.

    Subclasses must set ``num_samples`` and ``batch_size``, call :meth:`_init_indices`,
    and implement :meth:`get_batch_by_sample_indices`.

    Attributes
    ----------
    num_samples : int
        Total number of samples in the dataset.
    batch_size : int
        Number of samples per batch.
    drop_last : bool
        Whether the last batch is dropped if it has fewer than ``batch_size`` samples.
    indices : np.ndarray of shape (num_samples,)
        Shuffled integer positions array; reshuffled after each epoch.
    """

    num_samples: int
    batch_size: int

    def __init__(self, *, shuffle: bool = True, drop_last: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._shuffle = shuffle
        self.drop_last = drop_last

    def _init_indices(self) -> None:
        """Initialise the shuffled positions array.

        Must be called by subclasses after ``num_samples`` and ``batch_size`` are set.
        """
        self.indices = np.arange(self.num_samples, dtype="int64")
        if self._shuffle:
            self.shuffle()

    @property
    def num_batches(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        return int(np.ceil(self.num_samples / self.batch_size))

    def __len__(self) -> int:
        return self.num_batches

    def __getitem__(self, item: int) -> dict:
        original_item = item
        if item < 0:
            item += self.num_batches
        if not 0 <= item < self.num_batches:
            raise IndexError(f"Index {original_item} is out of bounds for dataset with {self.num_batches} batches.")
        start = item * self.batch_size
        stop = min((item + 1) * self.batch_size, self.num_samples)
        idx = self.indices[start:stop]
        return self.get_batch_by_sample_indices(idx)

    def on_epoch_end(self) -> None:
        if self._shuffle:
            self.shuffle()

    def shuffle(self) -> None:
        """Shuffle the dataset in-place."""
        np.random.shuffle(self.indices)

    @abstractmethod
    def get_batch_by_sample_indices(self, indices: np.ndarray) -> dict:
        """Return a batch for the given integer sample positions.

        Parameters
        ----------
        indices : np.ndarray
            1-D integer array of positions in ``[0, num_samples)``.

        Returns
        -------
        dict of str to np.ndarray
            Each array has shape ``(len(indices), ...)``.
        """
        ...
