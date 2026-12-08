from collections.abc import Callable

import numpy as np

from bayesflow.types import Shape
from bayesflow.utils import logging
from bayesflow.utils.decorators import allow_batch_size

from .simulator import Simulator


class CostAwareProposal(Simulator):
    """Samples a prior distribution based on a cost function.

    Simulation-based inference (SBI) can be expensive in terms of computational time.
    Its cost can often depend on the parameter values used in the simulation.
    Cost-aware SBI reduces the cost of simulating data by sampling the
    parameters from a proxy prior biased towards parameter values that have a lower simulation cost. The
    bias is introduced through rejection sampling whose acceptance probability is a
    function of a regularization of the cost, ``g(c(theta))``, where
    ``c(theta)`` is predicted by a cost interpolation model.
    """

    def __init__(
        self,
        prior: Callable[[], np.ndarray],
        cost_model,
        k: float | np.ndarray | list = 1.0,
        *,
        gmin: float = 0.2,
        max_attempts: int = 1000,
    ):
        """
        Initialize a cost-aware simulator that samples from a proxy prior that favours lower cost parameters.

        Parameters
        ----------
        prior : Callable[[], np.ndarray]
            A function that returns a single draw from the parameter prior.
        cost_model : Model
            A fitted cost interpolation model used to predict the cost of a batch
            of samples. It receives the whole samples dict or array unchanged,
            and is used to evaluate the acceptance probability.
        k : float, np.ndarray, list, optional
            Power factor for cost regularization. If a vector is provided, the total
            batch is split equally among the provided k values. Default is 1.0.
        gmin : float, optional
            Minimum value for the regularized cost used in the acceptance probability
            calculation. Default is 0.2.
        max_attempts : int, optional
            Maximum number of sampling batches to attempt before stopping and
            returning whatever has been collected. Default is 1000.
        """
        self.prior = prior
        self.cost_model = cost_model
        self.k = np.atleast_1d(np.asarray(k, dtype=float))
        if self.k.size == 0:
            raise ValueError("The 'k' argument cannot be an empty list or array.")
        if self.k.ndim != 1:
            raise ValueError(f"The 'k' argument must be a scalar or 1-d array, got shape {self.k.shape}.")
        self.gmin = gmin  # cost offset
        self.max_attempts = max_attempts

    def _extract_k(self, samples: dict[str, np.ndarray]) -> np.ndarray:
        """Extract the k values from the samples dictionary.

        Parameters
        ----------
        samples : dict of str to np.ndarray
            The samples dictionary.

        Returns
        -------
        k_vals : np.ndarray
            The k values.
        """
        try:
            k_vals = samples["k"]
        except KeyError:
            raise KeyError("Samples dictionary must contain 'k'.")

        return np.asarray(k_vals)

    @staticmethod
    def _subset(samples: dict[str, np.ndarray] | np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray] | np.ndarray:
        """Subset a batch of samples by a boolean mask."""
        if isinstance(samples, dict):
            return {key: val[mask] for key, val in samples.items()}
        return samples[mask]

    def sample_prior(self, batch_shape: Shape) -> dict[str, np.ndarray]:
        """Sample from the prior without any cost-aware rejection.

        Parameters
        ----------
        batch_shape : Shape
            The shape of the batch to sample. Typically, a tuple indicating the number
            of samples, but an int can also be passed.

        Returns
        -------
        data : dict of str to np.ndarray
            A dictionary with only a 'parameters' key, of shape
            ``(total_samples, *prior_shape)``.
        """
        total_samples = np.prod(batch_shape) if not isinstance(batch_shape, int) else batch_shape
        theta_samples = np.stack([self.prior() for _ in range(total_samples)])
        return {"parameters": theta_samples}

    @allow_batch_size
    def sample(
        self,
        batch_shape: Shape,
        cost_aware: bool = True,
    ) -> dict[str, np.ndarray]:
        """Sample the prior

        Parameters
        ----------
        batch_shape : Shape
            The shape of the batch to sample. Typically, a tuple indicating the number
            of samples, but an int can also be passed.
        cost_aware : bool, optional
            Whether to use rejection sampling based on cost. Default is True.

        Returns
        -------
        data : dict of str to np.ndarray
            A dictionary of sampled outputs. This typically includes:
            - 'parameters': An array of shape ``(total_samples, *prior_shape)``.
            - 'k': An array of shape ``(total_samples,)`` indicating which
              k value was used for each sample.
            - 'sample_weight': An array of shape ``(total_samples,)`` of importance
              weights computed by :py:meth:`compute_weights`. Named to match the
              ``sample_weight`` key consumed by the estimator loss functions.

            If ``cost_aware`` is False, only 'parameters' is returned
            (see :py:meth:`sample_prior`).
        """

        # Resolve total batch size
        if isinstance(batch_shape, int):
            total_samples = batch_shape
        else:
            total_samples = np.prod(batch_shape)

        if not cost_aware:
            return self.sample_prior(batch_shape)

        k_vals = self.k
        n_k = len(k_vals)

        samples_per_k = total_samples // n_k
        remainder = total_samples % n_k

        all_outputs = {}
        all_ks = []
        all_costs = []

        logging.info(f"Cost Aware simulator does rejection sampling of the prior for {n_k} different k values")

        for i, k_val in enumerate(k_vals):
            # Distribute remainder to the first few k values
            current_batch_size = samples_per_k + (1 if i < remainder else 0)
            if current_batch_size == 0:
                continue

            # Rejection sampling loop for parameters only
            accepted_theta = []
            accepted_costs = []
            current_count = 0
            attempts = 0
            while current_count < current_batch_size and attempts < self.max_attempts:
                attempts += 1
                needed = current_batch_size - current_count

                # Sample a batch of parameters from the prior
                sample_size = max(needed, current_batch_size)
                theta_batch = np.stack([self.prior() for _ in range(sample_size)])

                # Evaluate predicate; reuse these cost evaluations for the weights later
                mask, predicted_cost = self._predicate({"parameters": theta_batch}, k=k_val)
                accepted_batch = theta_batch[mask]

                if len(accepted_batch) > 0:
                    accepted_theta.append(accepted_batch)
                    accepted_costs.append(predicted_cost[mask])
                    current_count += len(accepted_batch)

            if current_count < current_batch_size:
                logging.warning(
                    f"Rejection sampling for k={k_val} reached max_attempts ({self.max_attempts}) "
                    f"without filling the batch. Collected {current_count} "
                    f"out of {current_batch_size} samples."
                )
                if n_k > 1:
                    raise RuntimeError(
                        f"Multiple Importance Sampling failed: k={k_val} did not get the full number of samples "
                        f"({current_count}/{current_batch_size}). This would lead to an incorrect mixture."
                    )

            # Concatenate and truncate to exact size
            if accepted_theta:
                theta_accepted = np.concatenate(accepted_theta)[:current_batch_size]
                cost_accepted = np.concatenate(accepted_costs)[:current_batch_size]
            else:
                logging.warning("No samples were accepted. Try adjusting gmin or k.")
                theta_accepted = np.array([]).reshape(0, *self.prior().shape)
                cost_accepted = np.array([])

            res = {"parameters": theta_accepted}

            for key, val in res.items():
                if key not in all_outputs:
                    all_outputs[key] = []
                all_outputs[key].append(val)

            # Use the actual number of accepted samples for k values to avoid length mismatch
            all_ks.append(np.full(len(theta_accepted), k_val))
            all_costs.append(cost_accepted)

        # Reconstruct results dictionary
        final_results = {key: np.concatenate(vals) for key, vals in all_outputs.items()}
        final_results["k"] = np.concatenate(all_ks)
        final_results["sample_weight"] = self.compute_weights(final_results, costs=np.concatenate(all_costs))

        return final_results

    def _regularize_cost(self, cost: np.ndarray, k: float) -> np.ndarray:
        """Regularize the predicted cost to get the acceptance probability.

        Parameters
        ----------
        cost : np.ndarray
            Predicted cost for each parameter value, with shape ``(batch_size,)``.
        k : float
            Power factor for cost regularization.

        Returns
        -------
        g_val : np.ndarray
            Regularized cost values with shape ``(batch_size,)``.
        """
        return np.maximum(self.gmin, (cost + self.gmin) ** k)

    def compute_weights_per_k(
        self, samples: dict[str, np.ndarray] | np.ndarray, k: float, costs: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute importance weights for samples using a scalar k.

        Parameters
        ----------
        samples : dict of str to np.ndarray or np.ndarray
            The samples to compute the weights for. The whole batch is passed to
            the ``cost_model`` unchanged.
        k : float
            Power factor for cost regularization.
        costs : np.ndarray, optional
            Predicted costs for the batch. If not provided, they are computed
            by evaluating the ``cost_model``.

        Returns
        -------
        weights : np.ndarray
            Importance weights for the samples, with shape ``(batch_size,)``.
        """
        if costs is None:
            costs = self.cost_model(samples)

        g_accepted = self._regularize_cost(costs, k=k)

        return g_accepted / np.sum(g_accepted) if len(g_accepted) > 0 else np.array([])

    def compute_weights(
        self, accepted_samples: dict[str, np.ndarray], costs: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute importance weights for the accepted samples.

        Parameters
        ----------
        accepted_samples : dict of str to np.ndarray
            A dictionary containing a 'k' array, with all other entries passed
            to the ``cost_model`` unchanged.
        costs : np.ndarray, optional
            Predicted costs for all samples, aligned with the row order of
            ``accepted_samples``. If not provided, they are computed by
            evaluating the ``cost_model``.

        Returns
        -------
        weights : np.ndarray
            Importance weights for the accepted samples.
        """
        k_vals = self._extract_k(accepted_samples)

        distinct_ks = np.unique(k_vals)
        weights = np.zeros_like(k_vals, dtype=float)

        for k in distinct_ks:
            mask = k_vals == k
            costs_k = None if costs is None else costs[mask]
            weights[mask] = self.compute_weights_per_k(self._subset(accepted_samples, mask), k, costs_k)

        return weights / len(distinct_ks)

    def compute_ess(self, accepted_samples: dict[str, np.ndarray]) -> float:
        """Compute the Effective Sample Size (ESS).

        Parameters
        ----------
        accepted_samples : dict of str to np.ndarray
            A dictionary containing a 'k' array, with all other entries passed
            to the ``cost_model`` unchanged.

        Returns
        -------
        ess : float
            The Effective Sample Size.
        """
        k_vals = self._extract_k(accepted_samples)

        n = len(k_vals)
        predicted_cost = self.cost_model(accepted_samples)
        g_val = np.empty(n, dtype=float)

        for k in np.unique(k_vals):
            mask = k_vals == k
            g_val[mask] = self._regularize_cost(predicted_cost[mask], k=k)

        return np.sum(g_val) ** 2 / (n * np.sum(g_val**2)) if n > 0 else 0.0

    def compute_cg(self, accepted_samples: dict[str, np.ndarray]) -> float:
        """Compute the Computational Gain (CG).

        Parameters
        ----------
        accepted_samples : dict of str to np.ndarray
            A dictionary containing a 'k' array, with all other entries passed
            to the ``cost_model`` unchanged.

        Returns
        -------
        cg : float
            The Computational Gain.
        """
        predicted_cost = self.cost_model(accepted_samples)
        n = len(predicted_cost)

        # sample new samples from the original prior
        samples_new = self.sample(batch_shape=(n,), cost_aware=False)
        prior_cost = self.cost_model(samples_new)

        avg_cost_prior = np.mean(prior_cost)
        avg_cost_accepted = np.mean(predicted_cost)

        return avg_cost_prior / avg_cost_accepted

    def compute_metrics(self, accepted_samples: dict[str, np.ndarray]) -> dict[str, float]:
        """Compute performance metrics for the cost-aware sampling.

        Parameters
        ----------
        accepted_samples : dict of str to np.ndarray
            The dict returned by :py:meth:`sample`, containing 'k' -- the k
            value each sample was accepted for.

        Returns
        -------
        metrics : dict of str to float
            A dictionary containing metrics 'ess' (Effective Sample Size)
            and 'cg' (Computational Gain).
        """
        # Effective Sample Size (ESS)
        ess = self.compute_ess(accepted_samples)

        # Computational Gain (CG)
        cg = self.compute_cg(accepted_samples)

        return {"ess": ess, "cg": cg}

    def _predicate(
        self, samples: dict[str, np.ndarray] | np.ndarray, k: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The cost-aware acceptance predicate.

        Given a batch of samples, this returns a boolean array indicating which
        samples are accepted based on their predicted cost, together with the
        predicted costs themselves so callers can reuse the evaluation.

        Parameters
        ----------
        samples : dict of str to np.ndarray or np.ndarray
            A batch of samples, as returned by :py:meth:`sample` or just the parameters.
            The whole batch is passed to the ``cost_model`` unchanged.
        k : float
            Power factor for cost regularization.

        Returns
        -------
        accept : np.ndarray
            A boolean array of shape ``(batch_size,)``.
        predicted_cost : np.ndarray
            The predicted cost for each sample, with shape ``(batch_size,)``,
            returned so callers can reuse the evaluation instead of re-running
            the ``cost_model``.
        """
        predicted_cost = self.cost_model(samples)

        g_val = self._regularize_cost(predicted_cost, k=k)

        # Acceptance probability = gmin / g(cost(theta))
        prob_accept = self.gmin / g_val

        # Rejection sampling: accept if random draw U(0, 1) <= prob_accept
        accept = np.random.random(len(prob_accept)) <= prob_accept
        return accept, predicted_cost
