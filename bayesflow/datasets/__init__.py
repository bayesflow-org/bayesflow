r"""
Datasets provide training batches to an estimator and thus determine the training strategy.
They are `keras.utils.PyDataset <https://keras.io/api/utils/preprocessing_utils/#pydataset-class>`__\ s.

- An :py:class:`~bayesflow.datasets.OnlineDataset` calls a :py:class:`~bayesflow.simulators.Simulator`
  for every batch.
- An :py:class:`~bayesflow.datasets.OfflineDataset` batches a finite pool of samples from one of the
  :py:mod:`~bayesflow.datasets.sources`, such as a :py:class:`~bayesflow.datasets.sources.MemorySource`,
  :py:class:`~bayesflow.datasets.sources.MappedSource` or :py:class:`~bayesflow.datasets.sources.FileSource`.

See the :doc:`datasets user guide </user_guide/datasets>` for when to use which.
"""

from . import sources
from .sources import Source, MemorySource, MappedSource, FileSource

from .offline_dataset import OfflineDataset
from .disk_dataset import DiskDataset
from .online_dataset import OnlineDataset

from .ensemble_dataset import EnsembleDataset
from .ensemble_online_dataset import EnsembleOnlineDataset
from .ensemble_offline_dataset import EnsembleOfflineDataset
from .ensemble_indexed_dataset import EnsembleIndexedDataset


from ..utils._docs import _add_imports_to_all

_add_imports_to_all(include_modules=["sources"], exclude=["Source", "MemorySource", "MappedSource", "FileSource"])
