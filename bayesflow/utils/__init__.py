"""
A collection of utility functions, mostly used for internal purposes.
"""

from .keras_utils import resolve_seed

from . import (
    importance_sampling,
    keras_utils,
    logging,
    numpy_utils,
    rng,
    serialization,
    tree,
)

from .callbacks import detailed_loss_callback

from .devices import devices

from .dict_utils import (
    convert_args,
    convert_kwargs,
    filter_kwargs,
    layer_kwargs,
    model_kwargs,
    sequential_kwargs,
    split_samples,
    split_tensors,
    split_arrays,
    squeeze_inner_estimates_dict,
    slice_maybe_nested,
    dim_maybe_nested,
    expand_singletons_to_common_length,
)

from .dispatch import (
    find_network,
    find_permutation,
    find_pooling,
    find_recurrent_net,
    find_summary_network,
    find_inference_network,
    find_distribution,
    find_scoring_rule,
    find_transform,
)

from .ecdf import simultaneous_ecdf_bands, ranks

from .functional import batched_call

from .git import (
    issue_url,
    pull_url,
    repo_url,
)

from .hparam_utils import find_batch_size, find_memory_budget
from .integrate import integrate, integrate_stochastic, DETERMINISTIC_METHODS, STOCHASTIC_METHODS

from .importance_sampling import importance_resample

from .io import (
    pickle_load,
    format_bytes,
    parse_bytes,
)

from .jacobian import (
    jacobian,
    jacobian_trace,
    jvp,
    vjp,
)

from .optimal_transport import optimal_transport

from .plot_utils import (
    check_estimates_prior_shapes,
    prepare_plot_data,
    add_titles_and_labels,
    prettify_subplots,
    make_quadratic,
    add_metric,
    compute_empirical_coverage,
)
from .serialization import serialize_value_or_type, deserialize_value_or_type

from .rng import next_seed_sequence, next_uint32, reseed_generator, reseed_random_state

from .tensor_utils import (
    concatenate_valid,
    concatenate_valid_shapes,
    expand,
    expand_as,
    expand_to,
    expand_left,
    expand_left_as,
    expand_left_to,
    expand_right,
    expand_right_as,
    expand_right_to,
    expand_tile,
    fill_triangular_matrix,
    non_batch_axis,
    off_diagonal_mean,
    pad,
    positive_diag,
    repeat_and_flatten,
    searchsorted,
    linsolve_batched,
    log_abs_det,
    size_of,
    stack_valid,
    tile_axis,
    tree_concatenate,
    tree_stack,
    weighted_mean,
)

from .classification import calibration_curve, confusion_matrix

from .validators import check_lengths_same

from ._docs import _add_imports_to_all

from .logging import format_duration

_add_imports_to_all(
    include_modules=["importance_sampling", "keras_utils", "logging", "numpy_utils", "rng", "serialization", "tree"]
)
