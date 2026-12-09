from bayesflow.types import Tensor
from bayesflow.utils.serialization import serializable, serialize

from .elementwise_transform import ElementwiseTransform
from .log_det_jac_utils import add_log_det_jac
from .transform import Transform


@serializable("bayesflow.adapters")
class MapTransform(Transform):
    """
    Implements a transform that applies a set of elementwise transforms
    to a subset of the data as given by a mapping.

    Parameters
    ----------
    transform_map : dict[str, ElementwiseTransform]
        Dictionary with variable names as keys and corresponding transforms as values.
    """

    def __init__(self, transform_map: dict[str, ElementwiseTransform]):
        self.transform_map = transform_map

    def __repr__(self):
        # if the transform map values are all the same type, use that type name
        transform_types = {type(transform) for transform in self.transform_map.values()}

        if len(transform_types) == 1:
            transform_type = transform_types.pop()
        else:
            transform_type = MapTransform

        if e := self.extra_repr():
            return f"{transform_type.__name__}({e})"

        return transform_type.__name__

    def get_config(self) -> dict:
        return serialize({"transform_map": self.transform_map})

    def forward(self, data: dict[str, Tensor], *, strict: bool = True, **kwargs) -> dict[str, Tensor]:
        data = data.copy()

        if strict:
            self._check_keys(data)

        for key, transform in self.transform_map.items():
            if key in data:
                data[key] = transform.forward(data[key], **kwargs)

        return data

    def inverse(self, data: dict[str, Tensor], *, strict: bool = False, **kwargs) -> dict[str, Tensor]:
        data = data.copy()

        if strict:
            self._check_keys(data)

        for key, transform in self.transform_map.items():
            if key in data:
                data[key] = transform.inverse(data[key], **kwargs)

        return data

    def log_det_jac(
        self,
        data: dict[str, Tensor],
        log_det_jac: dict[str, Tensor],
        *,
        strict: bool = True,
        inverse: bool = False,
        **kwargs,
    ) -> dict[str, Tensor]:
        log_det_jac = log_det_jac.copy()

        if strict:
            self._check_keys(data)

        for key, transform in self.transform_map.items():
            if key not in data:
                continue

            if key in log_det_jac:
                # keep earlier element-wise contributions aligned with the (possibly reshaped) data
                log_det_jac[key] = transform.rearrange_log_det_jac(log_det_jac[key], data[key], inverse=inverse)

            ldj = transform.log_det_jac(data[key], inverse=inverse, **kwargs)

            if ldj is not None:
                log_det_jac[key] = add_log_det_jac(log_det_jac.get(key), ldj)

        return log_det_jac

    def _check_keys(self, data: dict[str, Tensor]):
        required_keys = set(self.transform_map.keys())
        available_keys = set(data.keys())
        missing_keys = required_keys - available_keys

        if missing_keys:
            raise KeyError(f"Missing keys: {missing_keys!r}")
