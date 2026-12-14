import warnings

from .ensemble_offline_dataset import EnsembleOfflineDataset


class EnsembleIndexedDataset(EnsembleOfflineDataset):
    """Deprecated. Use :class:`~bayesflow.datasets.EnsembleOfflineDataset`."""

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "EnsembleIndexedDataset is deprecated. Use EnsembleOfflineDataset instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
