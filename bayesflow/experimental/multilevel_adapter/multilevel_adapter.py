import keras

from bayesflow.utils.serialization import serializable
from bayesflow.adapters import Adapter


@serializable("bayesflow.experimental")
class MultilevelAdapter(Adapter):
    """
    An Adapter for the batches of the MultilevelEstimator.

    Transforms the values of every node, as an :py:class:`~bayesflow.adapters.Adapter`
    would transform a dictionary of variables.
    """

    @classmethod
    def from_adapter(cls, adapter: Adapter) -> "MultilevelAdapter":
        """
        Creates a MultilevelAdapter with the transforms and settings of an Adapter.
        """
        multilevel_adapter = cls(
            device=adapter.device, differentiable=adapter.differentiable, jit_compile=adapter.jit_compile
        )
        multilevel_adapter.transforms = adapter.transforms

        return multilevel_adapter

    def __call__(self, batch: dict, *, inverse: bool = False, log_det_jac: bool = False, **kwargs):
        """
        Applies the transforms to the values of every node of a batch.

        Indices, groups and steps are left unchanged.

        Parameters
        ----------
        batch : dict
            A batch as returned by :py:func:`to_batch`.
        inverse : bool, optional
            Whether to apply the inverse of the transforms (default is False).
        log_det_jac : bool, optional
            Whether to also return the log-determinants of the transforms
            (default is False).
        **kwargs
            Additional keyword arguments passed to each transform.

        Returns
        -------
        dict or tuple[dict, dict[str, Tensor]]
            The adapted batch. With `log_det_jac`, also the log-determinant of
            every node, summed per dataset, with shape `(num_datasets,)`.
        """

        for node, entries in batch.items():
            if len(entries["indices"]) == 2:
                datasets = keras.ops.shape(entries["indices"]["dataset"])[0]

        result = {}
        jacobians = {}

        for node, entries in batch.items():
            if log_det_jac:
                values, node_jacobians = super().__call__(
                    entries["values"], inverse=inverse, strict=False, log_det_jac=True, **kwargs
                )
                jacobians[node] = keras.ops.zeros(datasets)

                for value in node_jacobians.values():
                    value = keras.ops.cast(value, keras.config.floatx())
                    jacobians[node] += sum_per_dataset(value, entries["indices"]["dataset"], datasets)
            else:
                values = super().__call__(entries["values"], inverse=inverse, strict=False, **kwargs)

            result[node] = entries | {"values": values}

        if log_det_jac:
            return result, jacobians

        return result


def sum_per_dataset(values, datasets, num_datasets):
    values = keras.ops.reshape(values, (keras.ops.shape(values)[0], -1))
    row_sums = keras.ops.sum(values, axis=-1)

    return keras.ops.segment_sum(row_sums, datasets, num_segments=num_datasets)
