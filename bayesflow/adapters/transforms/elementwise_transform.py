from typing import ClassVar, Union

from bayesflow.utils.serialization import serializable, deserialize
from bayesflow.types import Tensor


@serializable("bayesflow.adapters")
class ElementwiseTransform:
    """Base class on which other transforms are based"""

    #: Whether the transform only moves values around, i.e., has a permutation Jacobian.
    has_permutation_jacobian: ClassVar[bool] = False

    #: Whether ``log_det_jac`` returns one value per element of the data.
    has_elementwise_jacobian: ClassVar[bool] = True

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
        return None

    def rearrange_log_det_jac(self, log_det_jac: Tensor, inverse: bool = False) -> Tensor:
        """Rearrange the log-determinant of the Jacobian of earlier transforms like the data."""
        return log_det_jac
