from typing import ClassVar, Union

import keras.ops as ops

from bayesflow.utils.serialization import serializable, deserialize
from bayesflow.types import Tensor


@serializable("bayesflow.adapters")
class ElementwiseTransform:
    """Base class on which other transforms are based"""

    #: Whether the transform only moves values around, i.e., has a permutation Jacobian.
    has_permutation_jacobian: ClassVar[bool] = False

    def __call__(self, data: Tensor, inverse: bool = False, **kwargs) -> Tensor:
        if inverse:
            return self.inverse(data, **kwargs)

        return self.forward(data, **kwargs)

    @classmethod
    def from_config(cls, config: dict, custom_objects=None):
        return cls(**deserialize(config, custom_objects=custom_objects))

    def get_config(self) -> dict:
        raise NotImplementedError

    def forward(self, data: Tensor, **kwargs) -> Tensor:
        raise NotImplementedError

    def inverse(self, data: Tensor, **kwargs) -> Tensor:
        raise NotImplementedError

    def log_det_jac(self, data: Tensor, inverse: bool = False, **kwargs) -> Union[Tensor, None]:
        """Log-determinant of the Jacobian of the transform, evaluated at ``data``.

        Element-wise transforms return one contribution per value, i.e. an array with the same
        shape as ``data``, so that the contributions of individual coordinates can be masked
        before summing. Transforms that couple coordinates return one value per batch element.
        Returns ``None`` if the transform does not change volume.
        """
        return None

    def rearrange_log_det_jac(self, log_det_jac: Tensor, data: Tensor, inverse: bool = False) -> Tensor:
        """Rearrange accumulated log-Jacobian contributions in the same way as the data.

        Transforms that only change the layout of the data (e.g. adding or removing an axis)
        override this so that previously accumulated element-wise contributions keep matching
        the data. By default, contributions are returned unchanged.

        Parameters
        ----------
        log_det_jac : Tensor
            Contributions accumulated for this variable by the preceding transforms.
        data : Tensor
            The data as passed to :meth:`log_det_jac`, i.e. the input of the forward
            transform, or the output of the inverse transform if ``inverse=True``.
        inverse : bool, optional
            Whether the transform is applied in the inverse direction.
        """
        return log_det_jac

    @staticmethod
    def _sum_except_batch(data: Tensor) -> Tensor:
        b = ops.shape(data)[0]
        data = ops.reshape(data, (b, -1))
        return ops.sum(data, axis=1)
