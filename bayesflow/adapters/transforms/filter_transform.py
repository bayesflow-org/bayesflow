from collections.abc import Callable, Sequence, Mapping
from typing import Protocol

from bayesflow.types import Tensor
from bayesflow.utils import sum_except_batch
from bayesflow.utils.serialization import serializable, serialize

from .elementwise_transform import ElementwiseTransform
from .transform import Transform


class Predicate(Protocol):
    def __call__(self, key: str, value: Tensor, inverse: bool) -> bool:
        raise NotImplementedError


@serializable("bayesflow.adapters")
class FilterTransform(Transform):
    """
    Implements a transform that applies a different transform on a subset of the data.

    Used by other transforms and base adapter class.
    """

    def __init__(
        self,
        include: str | Sequence[str] = None,
        *,
        transform_constructor: Callable[..., ElementwiseTransform],
        predicate: Predicate = None,
        exclude: str | Sequence[str] = None,
        transform_map: Mapping[str, ElementwiseTransform] = None,
        **kwargs,
    ):
        super().__init__()

        if isinstance(include, str):
            include = [include]

        if isinstance(exclude, str):
            exclude = [exclude]

        self.transform_constructor = transform_constructor

        self.predicate = predicate
        self.include = include
        self.exclude = exclude

        self.kwargs = kwargs

        self.transform_map = transform_map or {}

    @property
    def has_permutation_jacobian(self) -> bool:
        return self.transform_constructor.has_permutation_jacobian

    @property
    def has_elementwise_jacobian(self) -> bool:
        return self.transform_constructor.has_elementwise_jacobian

    def __repr__(self):
        if e := self.extra_repr():
            return f"{self.transform_constructor.__name__}({e})"

        return self.transform_constructor.__name__

    def extra_repr(self) -> str:
        result = ""

        if self.predicate is not None:
            result += f"predicate={self.predicate.__name__}"

        if self.include is not None:
            if result:
                result += ", "

            result += f"include={self.include!r}"

        if self.exclude is not None:
            if result:
                result += ", "

            result += f"exclude={self.exclude!r}"

        return result

    def get_config(self) -> dict:
        config = {
            "include": self.include,
            "transform_constructor": self.transform_constructor,
            "predicate": self.predicate,
            "exclude": self.exclude,
            "transform_map": self.transform_map,
            **self.kwargs,
        }
        return serialize(config)

    def forward(self, data: dict[str, Tensor], *, strict: bool = True, **kwargs) -> dict[str, Tensor]:
        data = data.copy()

        if strict and self.include is not None:
            missing_keys = set(self.include) - set(data.keys())
            if missing_keys:
                raise KeyError(f"Missing keys from include list: {missing_keys!r}")

        for key, value in data.items():
            if self._should_transform(key, value, inverse=False):
                data[key] = self._apply_transform(key, value, inverse=False, **kwargs)

        return data

    def inverse(self, data: dict[str, Tensor], *, strict: bool = False, **kwargs) -> dict[str, Tensor]:
        data = data.copy()

        if strict and self.include is not None:
            missing_keys = set(self.include) - set(data.keys())
            if missing_keys:
                raise KeyError(f"Missing keys from include list: {missing_keys!r}")

        for key, value in data.items():
            if self._should_transform(key, value, inverse=True):
                data[key] = self._apply_transform(key, value, inverse=True, **kwargs)

        return data

    def _should_transform(self, key: str, value: Tensor, inverse: bool = False) -> bool:
        match self.predicate, self.include, self.exclude:
            case None, None, None:
                return True

            case None, None, exclude:
                return key not in exclude

            case None, include, None:
                return key in include

            case None, include, exclude:
                return key in include and key not in exclude

            case predicate, None, None:
                return predicate(key, value, inverse=inverse)

            case predicate, None, exclude:
                if key in exclude:
                    return False
                return predicate(key, value, inverse=inverse)

            case predicate, include, None:
                if key in include:
                    return True
                return predicate(key, value, inverse=inverse)

            case predicate, include, exclude:
                if key in exclude:
                    return False
                if key in include:
                    return True
                return predicate(key, value, inverse=inverse)

    def _apply_transform(self, key: str, value: Tensor, inverse: bool = False, **kwargs) -> Tensor:
        transform = self._get_transform(key)

        return transform(value, inverse=inverse, **kwargs)

    def _get_transform(self, key: str) -> ElementwiseTransform:
        if key not in self.transform_map:
            self.transform_map[key] = self.transform_constructor(**self.kwargs)

        return self.transform_map[key]

    def log_det_jac(
        self,
        data: dict[str, Tensor],
        log_det_jac: dict[str, Tensor],
        *,
        strict: bool = True,
        inverse: bool = False,
        reduce: bool = True,
        **kwargs,
    ):
        data = data.copy()

        if strict and self.include is not None:
            missing_keys = set(self.include) - set(data.keys())
            if missing_keys:
                raise KeyError(f"Missing keys from include list: {missing_keys!r}")

        for key, value in data.items():
            if not self._should_transform(key, value, inverse=inverse):
                continue

            transform = self._get_transform(key)

            if not reduce and not transform.has_elementwise_jacobian:
                raise ValueError(
                    f"{type(transform).__name__} has no log-Jacobian per element for {key!r}. "
                    "Use reduce_log_det_jac=True."
                )

            if not reduce and key in log_det_jac:
                log_det_jac[key] = transform.rearrange_log_det_jac(log_det_jac[key], inverse=inverse)

            ldj = transform.log_det_jac(value, inverse=inverse, **kwargs)

            if ldj is None:
                continue

            if reduce:
                ldj = sum_except_batch(ldj)

            if key in log_det_jac:
                log_det_jac[key] += ldj
            else:
                log_det_jac[key] = ldj

        return log_det_jac
