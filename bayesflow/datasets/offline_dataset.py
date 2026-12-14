from collections.abc import Callable, Mapping, Sequence

import numpy as np
import keras

from bayesflow.adapters import Adapter

from .helpers import apply_augmentations
from .sources import MemorySource, Source


class OfflineDataset(keras.utils.PyDataset):
    """Dataset that batches a finite source of samples.

    One epoch is one pass over all samples which are provided by a wrapped source.
    This class handles batching, shuffling, augmentations and the adapter.

    Parameters
    ----------
    data : Mapping[str, np.ndarray] or Source
        Samples to batch. A mapping of arrays whose first axis indexes samples is wrapped
        in a :class:`~bayesflow.datasets.sources.MemorySource`. For samples built on demand or
        loaded from files, pass a :class:`~bayesflow.datasets.sources.MappedSource` or
        :class:`~bayesflow.datasets.sources.FileSource`.
    batch_size : int
        Number of samples per batch.
    adapter : Adapter or None, optional
        Adapter applied to every batch.
    num_samples : int, optional
        Number of samples in a mapping ``data``. Inferred when ``None``.
    augmentations : Callable or Mapping[str, Callable] or Sequence[Callable], optional
        Stochastic transforms applied to each batch before the adapter, typically used
        only during training.
    shuffle : bool, optional
        Whether to shuffle at initialization and after each epoch. Default is ``True``.
    drop_last : bool, optional
        Whether to drop the last batch if it contains fewer than ``batch_size`` samples.
        Default is ``False``.
    **kwargs
        Additional keyword arguments passed to the base ``PyDataset``.

    Attributes
    ----------
    source : Source
        The source of samples.
    indices : np.ndarray
        Positions in ``[0, num_samples)`` in their current order.
    """

    def __init__(
        self,
        data: Mapping[str, np.ndarray] | Source,
        batch_size: int,
        adapter: Adapter | None = None,
        num_samples: int | None = None,
        *,
        augmentations: Callable | Mapping[str, Callable] | Sequence[Callable] | None = None,
        shuffle: bool = True,
        drop_last: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if isinstance(data, Source):
            if num_samples is not None:
                raise ValueError("num_samples is only supported for a mapping of arrays.")
            self.source = data
        elif isinstance(data, Mapping):
            self.source = MemorySource(data, num_samples=num_samples)
        else:
            raise TypeError(
                f"data must be a mapping of arrays or a Source, got {type(data).__name__}. "
                "To train on a prepared dataset, pass it to the estimator's fit method."
            )

        self.num_samples = len(self.source)
        self.batch_size = batch_size
        self.adapter = adapter
        self.augmentations = augmentations or []
        self.drop_last = drop_last
        self._shuffle = shuffle

        self.indices = np.arange(self.num_samples, dtype="int64")
        if shuffle:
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
        return self.get_batch_by_sample_indices(self.indices[start:stop])

    def on_epoch_end(self) -> None:
        if self._shuffle:
            self.shuffle()

    def shuffle(self) -> None:
        """Shuffle the dataset in-place."""
        np.random.shuffle(self.indices)

    def get_batch_by_sample_indices(self, indices: np.ndarray) -> dict:
        """Return the augmented and adapted batch for the given sample positions.

        Ensemble datasets call this method directly with their own index windows.

        Parameters
        ----------
        indices : np.ndarray
            Integer positions in ``[0, num_samples)``.

        Returns
        -------
        dict
            Batch with leading dimension ``len(indices)``.
        """
        batch = self.source.get_batch(indices)
        batch = apply_augmentations(batch, self.augmentations)
        if self.adapter is not None:
            batch = self.adapter(batch)
        return batch
