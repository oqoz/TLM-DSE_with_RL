from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

MINIMUM_VARIANCE = 1.0e-12
MINIMUM_EFFECTIVE_SAMPLE_COUNT = 3.0


@dataclass(frozen=True)
class CalibratedHypothesisFit:
    slope: float
    intercept: float
    weighted_coefficient_of_determination: float


@dataclass(frozen=True)
class HypothesisPosterior:
    log_marginal_likelihoods: npt.NDArray[np.float64]
    probabilities: npt.NDArray[np.float64]
    fits: tuple[CalibratedHypothesisFit, ...]
    effective_sample_count: float

    def mixture_prediction(self, simulated_latencies: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        slopes = np.asarray([fit.slope for fit in self.fits])
        intercepts = np.asarray([fit.intercept for fit in self.fits])
        calibrated = slopes[:, None] * simulated_latencies + intercepts[:, None]
        return (self.probabilities[:, None] * calibrated).sum(axis=0)

    def most_probable_hypothesis(self) -> tuple[int, float, CalibratedHypothesisFit]:
        index = int(np.argmax(self.probabilities))
        return index, float(self.probabilities[index]), self.fits[index]


def weighted_linear_fit(
    simulated: npt.NDArray[np.float64], measured: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> CalibratedHypothesisFit:
    total_weight = float(weights.sum())
    simulated_mean = float((weights * simulated).sum() / total_weight)
    measured_mean = float((weights * measured).sum() / total_weight)
    simulated_variance = float((weights * (simulated - simulated_mean) ** 2).sum() / total_weight)
    measured_variance = float((weights * (measured - measured_mean) ** 2).sum() / total_weight)
    covariance = float((weights * (simulated - simulated_mean) * (measured - measured_mean)).sum() / total_weight)
    if simulated_variance <= MINIMUM_VARIANCE or measured_variance <= MINIMUM_VARIANCE:
        return CalibratedHypothesisFit(slope=0.0, intercept=measured_mean, weighted_coefficient_of_determination=0.0)
    slope = covariance / simulated_variance
    return CalibratedHypothesisFit(
        slope=slope,
        intercept=measured_mean - slope * simulated_mean,
        weighted_coefficient_of_determination=min(1.0, covariance**2 / (simulated_variance * measured_variance)),
    )


def hypothesis_posterior(
    simulated_per_hypothesis: npt.NDArray[np.float64],
    measured: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
) -> HypothesisPosterior:
    effective_sample_count = max(float(weights.sum()), MINIMUM_EFFECTIVE_SAMPLE_COUNT)
    g_prior_scale = effective_sample_count
    fits = tuple(weighted_linear_fit(simulated, measured, weights) for simulated in simulated_per_hypothesis)
    log_marginal_likelihoods = np.asarray(
        [
            -0.5
            * (effective_sample_count - 1.0)
            * np.log1p(g_prior_scale * (1.0 - fit.weighted_coefficient_of_determination))
            if np.all(np.isfinite(simulated))
            else -np.inf
            for fit, simulated in zip(fits, simulated_per_hypothesis, strict=True)
        ]
    )
    shifted = log_marginal_likelihoods - log_marginal_likelihoods.max()
    probabilities = np.exp(shifted)
    return HypothesisPosterior(
        log_marginal_likelihoods=log_marginal_likelihoods,
        probabilities=probabilities / probabilities.sum(),
        fits=fits,
        effective_sample_count=effective_sample_count,
    )
