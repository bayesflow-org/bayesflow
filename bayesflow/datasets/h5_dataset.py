from collections.abc import Callable, Mapping, Sequence

import os
import pathlib as pl

import numpy as np
import keras

from bayesflow.adapters import Adapter

from .helpers import apply_augmentations


VALUES_KEY = "values"
OFFSETS_KEY = "offsets"
LENGTHS_SUFFIX = "_lengths"


def _import_h5py():
    try:
        import h5py
    except ImportError as e:
        raise ImportError(
            "H5Dataset and save_h5 require the optional dependency 'h5py'. Install it with `pip install h5py`."
        ) from e

    return h5py


def save_h5(
    path: os.PathLike,
    data: Mapping[str, np.ndarray | Sequence[np.ndarray]],
    *,
    compression: str | None = None,
) -> None:
    """Save simulations to a single ``.h5`` file that :py:class:`H5Dataset` can read.

    Each entry of ``data`` holds one value per simulation, indexed along the first axis:

    - A NumPy array of shape ``(num_samples, ...)`` is stored as a regular HDF5 dataset.
    - A list or tuple of arrays, one per simulation, is stored as a ragged entry. Their first
      axis (e.g., the number of observations) may differ between simulations, while all
      remaining axes must match. Following common HDF5 practice, the arrays are concatenated
      into a single ``values`` dataset, with an ``offsets`` dataset marking where each
      simulation starts and ends.

    Parameters
    ----------
    path : os.PathLike
        Where to write the file. An existing file is overwritten.
    data : Mapping[str, np.ndarray or Sequence[np.ndarray]]
        The simulations, keyed by variable name. All entries must hold the same number of simulations.
    compression : str, optional
        HDF5 compression filter passed to ``h5py``, e.g. ``"gzip"`` or ``"lzf"``. Default is no compression.

    Examples
    --------
    >>> save_h5(
    ...     "simulations.h5",
    ...     {
    ...         "theta": np.random.normal(size=(3, 2)),
    ...         # three simulations with 5, 8 and 2 observations of 4 features each
    ...         "x": [np.random.normal(size=(n, 4)) for n in (5, 8, 2)],
    ...     },
    ... )
    """
    h5py = _import_h5py()

    if not data:
        raise ValueError("Cannot save an empty mapping.")

    num_samples = {}
    with h5py.File(path, "w") as file:
        for key, value in data.items():
            if key.endswith(LENGTHS_SUFFIX) and key.removesuffix(LENGTHS_SUFFIX) in data:
                raise ValueError(
                    f"Key '{key}' clashes with the lengths H5Dataset returns for ragged key "
                    f"'{key.removesuffix(LENGTHS_SUFFIX)}'."
                )

            if isinstance(value, (list, tuple)):
                arrays = [np.asarray(v) for v in value]
                if not arrays:
                    raise ValueError(f"Ragged entry '{key}' contains no simulations.")
                if any(a.ndim == 0 for a in arrays):
                    raise ValueError(f"Every simulation of ragged entry '{key}' needs at least one axis.")
                trailing = {a.shape[1:] for a in arrays}
                if len(trailing) > 1:
                    raise ValueError(
                        f"Simulations of ragged entry '{key}' may only differ in their first axis, "
                        f"but have trailing shapes {sorted(trailing)}."
                    )

                lengths = np.array([a.shape[0] for a in arrays], dtype="int64")
                offsets = np.concatenate([[0], np.cumsum(lengths)]).astype("int64")

                group = file.create_group(key)
                group.create_dataset(VALUES_KEY, data=np.concatenate(arrays, axis=0), compression=compression)
                group.create_dataset(OFFSETS_KEY, data=offsets)
                num_samples[key] = len(arrays)
            else:
                array = np.asarray(value)
                if array.ndim == 0:
                    raise ValueError(f"Entry '{key}' must have a leading axis indexing the simulations.")
                file.create_dataset(key, data=array, compression=compression)
                num_samples[key] = array.shape[0]

    if len(set(num_samples.values())) > 1:
        pl.Path(path).unlink()
        raise ValueError(f"All entries must contain the same number of simulations, got {num_samples}.")


class H5Dataset(keras.utils.PyDataset):
    """A dataset that loads batches of pre-simulated data from a single ``.h5`` file for offline training.

    The expected internal structure is the one written by :py:func:`save_h5`::

        simulations.h5
        ├── theta            dataset of shape (num_samples, ...)
        ├── ...
        └── x                group for a ragged entry
            ├── values       dataset of shape (total_length, ...)
            └── offsets      dataset of shape (num_samples + 1,)

    Top-level datasets hold one simulation per index of their first axis. Groups with ``values`` and ``offsets``
    hold simulations whose first axis varies in length (e.g., time series of different durations): simulation
    ``i`` is ``values[offsets[i]:offsets[i + 1]]``. In each batch, these are padded with ``pad_value`` to the
    longest simulation of the batch, and their original lengths are returned under the key ``"<key>_lengths"``.

    Only the requested batch is read from disk, so the file may be much larger than the available memory.

    Parameters
    ----------
    path : os.PathLike
        Path to the ``.h5`` file.
    batch_size : int
        Number of samples per batch.
    adapter : Adapter or None
        Optional adapter to transform the loaded batch.
    keys : Sequence[str], optional
        The entries to load. Defaults to all top-level entries of the file.
    augmentations : Callable or Mapping[str, Callable] or Sequence[Callable], optional
        A single augmentation function, dictionary of augmentation functions, or sequence
        of augmentation functions to apply to the batch.

        If you provide a dictionary of functions, each function should accept one element
        of your output batch and return the corresponding transformed element.

        Otherwise, your function should accept the entire dictionary output and return a dictionary.

        Note: augmentations are applied before the adapter is called and are generally
        transforms that you only want to apply during training.
    shuffle : bool, optional
        Whether to shuffle the dataset at initialization and at the end of each epoch.
        Default is ``True``.
    drop_last : bool, optional
        Whether to drop the last batch if it contains fewer than ``batch_size`` samples.
        Default is ``False``.
    pad_value : float, optional
        Value used to pad ragged entries. Default is ``0.0``.
    **kwargs
        Additional keyword arguments passed to the base ``PyDataset``.
    """

    def __init__(
        self,
        path: os.PathLike,
        *,
        batch_size: int,
        adapter: Adapter | None,
        keys: Sequence[str] = None,
        augmentations: Callable | Mapping[str, Callable] | Sequence[Callable] = None,
        shuffle: bool = True,
        drop_last: bool = False,
        pad_value: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        h5py = _import_h5py()

        self.path = pl.Path(path)
        self.batch_size = batch_size
        self.adapter = adapter
        self.drop_last = drop_last
        self.pad_value = pad_value
        self.augmentations = augmentations or []

        # the file is opened lazily in each process, since h5py file handles cannot be pickled
        self._file = None
        self._file_pid = None
        self._offsets = {}

        with h5py.File(self.path, "r") as file:
            self.keys = list(keys) if keys is not None else list(file.keys())
            if not self.keys:
                raise ValueError(f"The file '{self.path}' contains no entries.")

            self.ragged_keys = set()
            num_samples = {}
            for key in self.keys:
                if key not in file:
                    raise KeyError(f"Key '{key}' not found in '{self.path}'. Available keys: {list(file.keys())}.")

                entry = file[key]
                if isinstance(entry, h5py.Group):
                    if VALUES_KEY not in entry or OFFSETS_KEY not in entry:
                        raise ValueError(
                            f"Group '{key}' must contain '{VALUES_KEY}' and '{OFFSETS_KEY}' datasets "
                            f"to be read as a ragged entry. Use `save_h5` to write compatible files."
                        )
                    self.ragged_keys.add(key)
                    num_samples[key] = entry[OFFSETS_KEY].shape[0] - 1
                else:
                    num_samples[key] = entry.shape[0]

            for key in self.ragged_keys:
                if key + LENGTHS_SUFFIX in self.keys:
                    raise ValueError(f"Key '{key}{LENGTHS_SUFFIX}' clashes with the lengths of ragged key '{key}'.")

        if len(set(num_samples.values())) > 1:
            raise ValueError(f"All entries must contain the same number of simulations, got {num_samples}.")

        self.num_samples = next(iter(num_samples.values()))
        self.indices = np.arange(self.num_samples, dtype="int64")

        self._shuffle = shuffle
        if self._shuffle:
            self.shuffle()

    def __getitem__(self, item) -> dict[str, np.ndarray]:
        # copy so we can give error messages with the original input
        original_item = item

        if item < 0:
            item += self.num_batches

        if not 0 <= item < self.num_batches:
            raise IndexError(f"Index {original_item} is out of bounds for dataset with {self.num_batches} batches.")

        start = item * self.batch_size
        stop = min((item + 1) * self.batch_size, self.num_samples)
        idx = self.indices[start:stop]

        return self.get_batch_by_sample_indices(idx)

    def get_batch_by_sample_indices(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        indices = np.asarray(indices, dtype="int64")
        file = self._get_file()

        # h5py requires increasing indices for fancy indexing, so read sorted and restore the order afterwards
        order = np.argsort(indices)
        sorted_indices = indices[order]
        inverse = np.argsort(order)

        batch = {}
        for key in self.keys:
            if key in self.ragged_keys:
                batch[key], batch[key + LENGTHS_SUFFIX] = self._read_ragged(file[key], indices)
            else:
                batch[key] = file[key][sorted_indices][inverse]

        batch = apply_augmentations(batch, self.augmentations)

        if self.adapter is not None:
            batch = self.adapter(batch)

        return batch

    def _read_ragged(self, group, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # offsets are small (one integer per simulation), so keep them in memory instead of re-reading every batch
        key = group.name.lstrip("/")
        if key not in self._offsets:
            self._offsets[key] = group[OFFSETS_KEY][:]
        offsets = self._offsets[key]
        values = group[VALUES_KEY]

        starts = offsets[indices]
        lengths = offsets[indices + 1] - starts

        padded = np.full((len(indices), int(lengths.max(initial=0)), *values.shape[1:]), self.pad_value, values.dtype)
        for i, (start, length) in enumerate(zip(starts, lengths)):
            padded[i, :length] = values[start : start + length]

        return padded, lengths

    def _get_file(self):
        # reopen in forked worker processes, which must not share the parent's handle
        if self._file is None or self._file_pid != os.getpid():
            h5py = _import_h5py()
            self._file = h5py.File(self.path, "r")
            self._file_pid = os.getpid()

        return self._file

    def close(self):
        """Close the underlying file. It is reopened automatically on the next access."""
        if self._file is not None:
            self._file.close()
            self._file = None
            self._file_pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        state["_file_pid"] = None
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def on_epoch_end(self):
        if self._shuffle:
            self.shuffle()

    @property
    def num_batches(self):
        if self.drop_last:
            return self.num_samples // self.batch_size
        return int(np.ceil(self.num_samples / self.batch_size))

    def __len__(self) -> int:
        return self.num_batches

    def shuffle(self):
        np.random.shuffle(self.indices)
