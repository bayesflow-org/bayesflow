from collections.abc import Callable

import os
import pathlib as pl

from bayesflow.utils import pickle_load

from .mapped_source import MappedSource


class FileSource(MappedSource):
    """Samples stored one per file in a directory.

    Files matching ``pattern`` are loaded in sorted order with ``load_fn``. Equivalent to a
    :class:`~bayesflow.datasets.sources.MappedSource` with the file paths as indices and ``load_fn``
    as ``map_fn``.

    Parameters
    ----------
    root : os.PathLike
        Directory containing the sample files.
    pattern : str, optional
        Glob pattern used to match files inside ``root``. Default is ``"*.pkl"``.
    load_fn : Callable, optional
        Function that loads one file and returns a sample dict.
        Defaults to :func:`~bayesflow.utils.pickle_load`.
    """

    def __init__(self, root: os.PathLike, pattern: str = "*.pkl", load_fn: Callable | None = None):
        self.root = pl.Path(root)
        self.load_fn = load_fn or pickle_load
        super().__init__(sorted(map(str, self.root.glob(pattern))), self.load_fn)

    @property
    def files(self) -> list[str]:
        """Paths of the sample files, in sorted order."""
        return self.indices
