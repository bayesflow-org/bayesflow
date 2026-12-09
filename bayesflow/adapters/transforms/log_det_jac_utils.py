"""Helpers for accumulating the log-determinant-Jacobian contributions of adapter transforms.

Element-wise transforms return one contribution per transformed value, i.e. an array with the
same shape as the data. Keeping the contributions unreduced lets consumers such as
:meth:`~bayesflow.BasicEstimator.log_prob` drop the contributions of fixed (conditioned-on)
coordinates before summing. Transforms that couple coordinates (e.g. ``AsSimplex``) can only
return one value per batch element, which can be summed with the others but not masked.
"""

import keras.ops as ops

from bayesflow.types import Tensor


def sum_except_batch(log_det_jac: Tensor) -> Tensor:
    """Sum a log-Jacobian contribution over all axes except the first (batch) axis."""
    batch_size = ops.shape(log_det_jac)[0]
    return ops.sum(ops.reshape(log_det_jac, (batch_size, -1)), axis=1)


def add_log_det_jac(current: Tensor | None, update: Tensor | None) -> Tensor | None:
    """Add two log-Jacobian contributions of the same variable without broadcasting between them.

    Contributions of identical shape are added element-wise. Otherwise, e.g. when one of them was
    already reduced to one value per batch element, both are summed over their non-batch axes
    first. This keeps the total exact, but the result can no longer be split by coordinate.
    Broadcasting is never used, since it would silently duplicate values
    (e.g. shapes ``(1, 3)`` and ``(1,)`` for a batch of size one).
    """
    if current is None:
        return update

    if update is None:
        return current

    if tuple(ops.shape(current)) == tuple(ops.shape(update)):
        return current + update

    return sum_except_batch(current) + sum_except_batch(update)


def is_elementwise_log_det_jac(log_det_jac: Tensor, data: Tensor) -> bool:
    """Whether ``log_det_jac`` holds one contribution per value of ``data``."""
    return tuple(ops.shape(log_det_jac)) == tuple(ops.shape(data))


def rearrange_like_data(transform, log_det_jac: Tensor, data: Tensor, inverse: bool = False) -> Tensor:
    """Apply a layout-only transform (e.g. ``ExpandDims``) to element-wise log-Jacobian contributions.

    ``data`` is what the transform's ``log_det_jac`` receives: the forward input, or the inverse
    output if ``inverse=True``. Contributions that were already reduced to one value per batch
    element are returned unchanged.
    """
    if inverse:
        if is_elementwise_log_det_jac(log_det_jac, transform.forward(data)):
            return transform.inverse(log_det_jac)
    elif is_elementwise_log_det_jac(log_det_jac, data):
        return transform.forward(log_det_jac)

    return log_det_jac


def masked_sum_log_det_jac(log_det_jac: Tensor, data: Tensor, mask: Tensor | None = None) -> Tensor:
    """Sum log-Jacobian contributions over all non-batch axes, skipping coordinates where ``mask`` is zero.

    Parameters
    ----------
    log_det_jac : Tensor
        Contributions for ``data``, as returned by an adapter with ``reduce_log_det_jac=False``.
    data : Tensor
        The adapted variable the contributions belong to.
    mask : Tensor, optional
        Mask broadcastable to ``data``. Coordinates where it is zero (e.g. fixed targets) do not
        contribute. Selected with ``where`` rather than a product, so that infinite contributions of
        excluded coordinates do not turn into NaN.

    Raises
    ------
    ValueError
        If a mask is given but the contributions were already reduced to one value per batch element,
        e.g. by a transform that couples coordinates such as ``as_simplex``.
    """
    if mask is not None:
        if not is_elementwise_log_det_jac(log_det_jac, data):
            raise ValueError(
                "The adapter's log-Jacobian cannot be restricted to the coordinates selected by the mask, "
                "because it was reduced to one value per batch element. This happens with transforms that "
                "couple coordinates (as_simplex, as_covariance_matrix, as_correlation_matrix) or that "
                "change the shape of a variable after a log-Jacobian was recorded. "
                "Use such transforms only for variables that are not masked."
            )

        mask = ops.cast(ops.broadcast_to(mask, ops.shape(log_det_jac)), "bool")
        log_det_jac = ops.where(mask, log_det_jac, ops.zeros_like(log_det_jac))

    return sum_except_batch(log_det_jac)
