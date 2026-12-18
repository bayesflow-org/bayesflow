from typing import ClassVar

from bayesflow.utils.serialization import serializable, deserialize
from bayesflow.types import Tensor


@serializable("bayesflow.adapters")
class CoupledTransform:
    """Base class for transforms that couple the values of a variable, e.g., :py:class:`AsSimplex`.

    Their log-determinant of the Jacobian has one value per batch element.
    """

    #: Whether the transform only moves values around, i.e., has a permutation Jacobian.
    has_permutation_jacobian: ClassVar[bool] = False

    #: Whether ``log_det_jac`` returns one value per element of the data.
    has_elementwise_jacobian: ClassVar[bool] = False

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

    def log_det_jac(self, data: Tensor, inverse: bool = False, **kwargs) -> Tensor:
        raise NotImplementedError
