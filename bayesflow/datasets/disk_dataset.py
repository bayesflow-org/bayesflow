from collections.abc import Callable, Mapping, Sequence

import os
import warnings

from bayesflow.adapters import Adapter

from .sources import FileSource
from .offline_dataset import OfflineDataset


class DiskDataset(OfflineDataset):
    """Deprecated. Use ``OfflineDataset(FileSource(root, pattern, load_fn), batch_size, adapter)``.

    Parameters
    ----------
    root : os.PathLike
        Directory containing the sample files.
    pattern : str, optional
        Glob pattern used to match files inside ``root``. Default is ``"*.pkl"``.
    batch_size : int
        Number of samples per batch.
    load_fn : Callable, optional
        Function that loads one file and returns a sample dict.
        Defaults to :func:`~bayesflow.utils.pickle_load`.
    adapter : Adapter or None
        Adapter applied to every batch.
    augmentations : Callable or Mapping[str, Callable] or Sequence[Callable], optional
        Stochastic transforms applied to each batch before the adapter.
    shuffle : bool, optional
        Whether to shuffle at initialization and after each epoch. Default is ``True``.
    drop_last : bool, optional
        Whether to drop the last batch if it contains fewer than ``batch_size`` samples.
        Default is ``False``.
    **kwargs
        Additional keyword arguments passed to the base ``PyDataset``.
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
        warnings.warn(
            "DiskDataset is deprecated. Use OfflineDataset(FileSource(root, pattern, load_fn), ...) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            FileSource(root, pattern=pattern, load_fn=load_fn),
            batch_size=batch_size,
            adapter=adapter,
            augmentations=augmentations,
            shuffle=shuffle,
            drop_last=drop_last,
            **kwargs,
        )

    @property
    def files(self) -> list[str]:
        """Paths of the sample files, in sorted order."""
        return self.source.files
