from collections.abc import Callable, Mapping, Sequence

import os
import pathlib as pl

from bayesflow.adapters import Adapter
from bayesflow.utils import pickle_load

from .mapped_dataset import MappedDataset


# def DiskDataset(root, *, pattern="*.pkl", batch_size, load_fn=None, adapter, **kwargs):
#     files = sorted(Path(root).glob(pattern))
#     return MappedDataset(indices=files, map_fn=load_fn or pickle_load, batch_size=batch_size,
#                           adapter=adapter, **kwargs)


class DiskDataset(MappedDataset):
    """Dataset that loads one sample per file from a directory.

    Globs ``root`` for files matching ``pattern``; each matched file is loaded
    as one sample via ``load_fn``. A thin convenience wrapper around
    :class:`~bayesflow.datasets.MappedDataset` with ``indices=files`` and
    ``map_fn=load_fn``.

    Parameters
    ----------
    root : os.PathLike
        Directory containing the sample files.
    pattern : str, default="*.pkl"
        Glob pattern used to match files inside ``root``.
    batch_size : int
        Number of samples per batch.
    load_fn : Callable, optional
        Function that loads one file and returns a sample dict.
        Defaults to :func:`~bayesflow.utils.pickle_load`.
    adapter : Adapter or None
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
    """

    def __init__(
        self,
        root: os.PathLike,
        *,
        pattern: str = "*.pkl",
        batch_size: int,
        load_fn: Callable = None,
        adapter: Adapter | None,
        augmentations: Callable | Mapping[str, Callable] | Sequence[Callable] = None,
        shuffle: bool = True,
        drop_last: bool = False,
        **kwargs,
    ):
        self.root = pl.Path(root)
        self.load_fn = load_fn or pickle_load
        files = list(map(str, self.root.glob(pattern)))

        super().__init__(
            indices=files,
            map_fn=self.load_fn,
            batch_size=batch_size,
            adapter=adapter,
            augmentations=augmentations,
            shuffle=shuffle,
            drop_last=drop_last,
            **kwargs,
        )

    @property
    def files(self) -> list[str]:
        """List of file paths in the dataset."""
        return self._index_pool
