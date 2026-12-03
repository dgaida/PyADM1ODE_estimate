"""Settings of the estimators that may be changed through an API.

:class:`EstimationSettings` holds what a user or a service above this package
may change on an estimator without touching code: which estimator runs, the
UKF's filter options and its Q/R/P0 parameters (``theta``), the PINN's
architecture and rolling window, the observer's checkpoint and training recipe,
and the sliding-window driver of the online observer. The dataset, the plant
behind the process model and the filter internals (sigma-point algebra,
constraint handling) are not settings.

The runtime objects (:class:`~pyadm1ode_estimation.estimation.estimators.UkfEstimator`,
:class:`~pyadm1ode_estimation.estimation.filter_tuning.filter_runners.UkfRunner`,
the PINN and observer classes) stay what they are; the functions in
:mod:`.estimator` move values between them and these models.

Example:
    >>> settings = EstimationSettings.from_document({"ukf": {"variant": "adcore"}})
    >>> settings.ukf.theta is None          # the reference theta of the variant
    True
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pyadm1.core.adm1 import STATE_SIZE
from pyadm1.settings import STRICT, SettingsModel, parameter_model
from pydantic import BeforeValidator, Field, field_validator, model_validator

from ..estimation.estimators import DEFAULT_OBSERVER_CHECKPOINT, ObserverEstimator
from ..estimation.filter_tuning.filter_runners import VARIANT_STATES
from ..estimation.quickstart import DEFAULT_SENSOR_NOISE_STD
from ..estimation.specs import BLOCK_INDICES


def _plain_floats(value: Any) -> Any:
    """numpy arrays and scalars as plain Python values, so Pydantic can check them."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [v.item() if isinstance(v, np.generic) else v for v in value]
    return value


#: A vector of floats; numpy arrays are accepted as the tuners produce them.
FloatVector = Annotated[list[float], BeforeValidator(_plain_floats)]


def _check_vector(
    name: str,
    value: list[float] | None,
    length: int | None,
    minimum: float,
    strict: bool,
) -> None:
    """Length and range check of one theta vector; ``None`` passes."""
    if value is None:
        return
    if length is not None and len(value) != length:
        raise ValueError(f"{name} needs exactly {length} entries, got {len(value)}")
    if not value:
        raise ValueError(f"{name} must not be empty")
    bad = [
        v
        for v in value
        if not np.isfinite(v) or (v <= minimum if strict else v < minimum)
    ]
    if bad:
        bound = f"> {minimum:g}" if strict else f">= {minimum:g}"
        raise ValueError(
            f"every entry of {name} must be finite and {bound}, got {bad[:3]}"
        )


# ----------------------------------------------------------------------
# UKF
# ----------------------------------------------------------------------
class ThetaSettings(SettingsModel):
    """Q, R and P0 parameters of the UKF, the ``theta`` of the filter tuning.

    Every field is optional; the defaults leave the filter as
    :func:`~pyadm1ode_estimation.estimation.build_ukf` builds it. The tuners
    produce these values as plain dicts (``cmaes_<variant>_winner.json``), which
    :func:`load_theta` reads and :meth:`to_theta` writes back.

    Attributes:
        q_scale: Multiplier on the process noise std per state block.
        q_groups: The state blocks ``q_scale`` refers to; ``None`` uses the
            ADM1 blocks of :data:`~pyadm1ode_estimation.estimation.BLOCK_INDICES`.
        q_diag: Absolute process noise variance per ADM1 state (41 entries);
            replaces the std of the spec.
        process_noise_scale: Global multiplier on the process noise std.
        r_scale: Global multiplier on the measurement noise std.
        r_diag: Absolute measurement noise variance per observation channel.
        fos_noise: Std of the FOS titration [mg/L]; ``None`` keeps the runner's value.
        tac_noise: Std of the TAC titration [mg/L]; ``None`` keeps the runner's value.
        p0_scale: Multiplier on the relative std of the initial covariance.
        std_scale: Post-hoc multiplier on the reported std per ADM1 state (41
            entries); does not change the estimate.
        sigma_hi: Upper clip of the sigma fit that produced ``std_scale``;
            bookkeeping of the tuners, not read by the filter.
        gamma: Inflation of the sigma fit that produced ``std_scale``;
            bookkeeping of the tuners, not read by the filter.
    """

    model_config = STRICT

    q_scale: dict[str, float] = Field(
        default_factory=dict,
        description="Multiplier on the process noise std per state block {block: factor}; blocks of q_groups, "
        "else the ADM1 blocks of BLOCK_INDICES.",
    )
    q_groups: dict[str, list[int]] | None = Field(
        None,
        description="State blocks q_scale refers to {name: ADM1 indices 0..40}; null uses BLOCK_INDICES.",
    )
    q_diag: FloatVector | None = Field(
        None,
        description="Absolute process noise variance per ADM1 state (41 entries); replaces the spec's std.",
    )
    process_noise_scale: float = Field(
        1.0, gt=0, description="Global multiplier on the process noise std [-]."
    )
    r_scale: float = Field(
        1.0, gt=0, description="Global multiplier on the measurement noise std [-]."
    )
    r_diag: FloatVector | None = Field(
        None,
        description="Absolute measurement noise variance per observation channel, in channel order.",
    )
    fos_noise: float | None = Field(
        None,
        gt=0,
        description="Std of the FOS titration [mg/L]; null keeps the default.",
    )
    tac_noise: float | None = Field(
        None,
        gt=0,
        description="Std of the TAC titration [mg/L]; null keeps the default.",
    )
    p0_scale: float = Field(
        1.0,
        gt=0,
        description="Multiplier on the relative std of the initial covariance [-].",
    )
    std_scale: FloatVector | None = Field(
        None,
        description="Post-hoc multiplier on the reported std per ADM1 state (41 entries); the estimate is unchanged.",
    )
    sigma_hi: float | None = Field(
        None,
        gt=0,
        description="Upper clip of the sigma fit behind std_scale; bookkeeping, not read by the filter.",
    )
    gamma: float | None = Field(
        None,
        gt=0,
        description="Inflation of the sigma fit behind std_scale; bookkeeping, not read by the filter.",
    )

    @field_validator("q_diag")
    @classmethod
    def _q_diag(cls, value: list[float] | None) -> list[float] | None:
        _check_vector("q_diag", value, STATE_SIZE, 0.0, strict=False)
        return value

    @field_validator("std_scale")
    @classmethod
    def _std_scale(cls, value: list[float] | None) -> list[float] | None:
        _check_vector("std_scale", value, STATE_SIZE, 0.0, strict=True)
        return value

    @field_validator("r_diag")
    @classmethod
    def _r_diag(cls, value: list[float] | None) -> list[float] | None:
        _check_vector("r_diag", value, None, 0.0, strict=False)
        return value

    @field_validator("q_groups")
    @classmethod
    def _q_groups(
        cls, value: dict[str, list[int]] | None
    ) -> dict[str, list[int]] | None:
        if value is None:
            return value
        for name, indices in value.items():
            bad = [i for i in indices if not 0 <= i < STATE_SIZE]
            if bad:
                raise ValueError(
                    f"q_groups[{name!r}]: ADM1 indices must lie in [0, {STATE_SIZE - 1}], got {bad}"
                )
        return value

    @model_validator(mode="after")
    def _q_scale_blocks(self) -> ThetaSettings:
        known = self.q_groups if self.q_groups else BLOCK_INDICES
        unknown = sorted(set(self.q_scale) - set(known))
        if unknown:
            raise ValueError(
                f"q_scale names unknown block(s) {unknown}; known are {sorted(known)}"
            )
        bad = sorted(name for name, factor in self.q_scale.items() if not factor > 0)
        if bad:
            raise ValueError(f"q_scale factor(s) {bad} must be positive")
        return self

    def to_theta(self) -> dict[str, Any]:
        """The plain dict the filter runners take: only the values that differ from the defaults."""
        return self.model_dump(exclude_defaults=True, exclude_none=True)


def load_theta(path: str | Path) -> ThetaSettings:
    """Read a filter parameter set from a tuning result file.

    The file is a JSON document with the parameters under ``"theta"``, as the
    tuners write it (``cmaes_<variant>_winner.json`` in
    ``estimation/reference/``). A document without that key is taken to be the
    theta itself.

    Args:
        path: The file.

    Returns:
        The validated parameters.

    Raises:
        SettingsValidationError: If the file holds an unknown key, a vector of
            the wrong length or a value out of range.
    """
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    theta = (
        document.get("theta", document) if isinstance(document, Mapping) else document
    )
    return ThetaSettings.from_document(theta or {})


def available_sensors() -> list[str]:
    """The built-in sensor names a UKF may observe, the keys of ``sensor_noise``."""
    return sorted(DEFAULT_SENSOR_NOISE_STD)


class UkfSettings(SettingsModel):
    """Settings of the square-root UKF on the ADM1 states (``ukf``).

    Attributes:
        variant: Which states are estimated.
        theta: Q/R/P0 parameters; ``None`` loads the shipped CMA-ES reference of
            the variant when the estimator is built or the settings are applied.
        fostac_every_days: Interval of the FOS/TAC titration [d]; ``0`` or
            ``None`` means no titration. With ``theta`` ``None``, ``None`` takes
            the interval of the reference run.
        prune: Simulate only the estimated digester and its gas storage.
        alpha: Spread of the sigma points.
        beta: Prior knowledge of the distribution; 2 is optimal for a Gaussian.
        kappa: Secondary scaling parameter.
        gamma_override: Fixed sigma-point radius; ``None`` keeps ``sqrt(n + lambda)``.
        sensor_noise: Measurement noise std per built-in sensor name, replacing
            the default of :data:`~pyadm1ode_estimation.estimation.quickstart.DEFAULT_SENSOR_NOISE_STD`.
        initial_uncertainty_relative: Relative std of the initial covariance;
            ``theta.p0_scale`` multiplies it.
        process_noise_scale: Global multiplier on the process noise;
            ``theta.process_noise_scale`` multiplies it.
    """

    model_config = STRICT

    variant: str = Field(
        "full",
        description="Estimated states: 'full' (41), 'adcore' (18, acid + digester core) or 'adcore_vfa' (21).",
    )
    theta: ThetaSettings | None = Field(
        None,
        description="Q/R/P0 parameters; null: the shipped CMA-ES reference of the variant.",
    )
    fostac_every_days: float | None = Field(
        None,
        ge=0,
        description="Interval of the FOS/TAC titration [d]; 0 or null: none (null with theta null: as the reference run).",
    )
    prune: bool = Field(
        True,
        description="Simulate only the estimated digester and its gas storage; same estimate, about 2x faster.",
    )
    alpha: float = Field(
        1.0,
        gt=0,
        description="Sigma-point spread [-]; 1 is the unscaled Julier-Uhlmann setting.",
    )
    beta: float = Field(
        2.0,
        ge=0,
        description="Distribution parameter of the sigma points [-]; 2 for a Gaussian.",
    )
    kappa: float = Field(0.0, description="Secondary sigma-point scaling [-].")
    gamma_override: float | None = Field(
        None,
        gt=0,
        description="Fixed sigma-point radius; null keeps the canonical sqrt(n + lambda).",
    )
    sensor_noise: dict[str, float] = Field(
        default_factory=dict,
        description="Measurement noise std per built-in sensor name, e.g. {'q_gas': 25.0}; a missing name keeps the default.",
    )
    initial_uncertainty_relative: float = Field(
        0.05,
        gt=0,
        description="Relative std per state of the initial covariance [-]; theta.p0_scale multiplies it.",
    )
    process_noise_scale: float = Field(
        1.0,
        gt=0,
        description="Global multiplier on the process noise std [-]; theta.process_noise_scale multiplies it.",
    )

    @field_validator("variant")
    @classmethod
    def _known_variant(cls, value: str) -> str:
        if value not in VARIANT_STATES:
            raise ValueError(
                f"unknown variant {value!r}; known are {sorted(VARIANT_STATES)}"
            )
        return value

    @field_validator("sensor_noise")
    @classmethod
    def _known_sensors(cls, value: dict[str, float]) -> dict[str, float]:
        lowered = {name.lower(): std for name, std in value.items()}
        unknown = sorted(set(lowered) - set(DEFAULT_SENSOR_NOISE_STD))
        if unknown:
            raise ValueError(
                f"unknown sensor(s) {unknown}; built-in names are {available_sensors()}"
            )
        bad = sorted(name for name, std in lowered.items() if not std > 0)
        if bad:
            raise ValueError(f"sensor noise of {bad} must be positive")
        return lowered


# ----------------------------------------------------------------------
# PINN v2
# ----------------------------------------------------------------------
class PinnRollSettings(SettingsModel):
    """Causal rolling window of PINN v2, see :class:`~pyadm1ode_estimation.estimation.pinn.rolling.RollingConfig`."""

    model_config = STRICT

    window_days: float = Field(
        10.0, gt=0, description="Length of the training window [d]."
    )
    cadence_hours: float = Field(
        24.0, gt=0, description="Hours between two retrainings [h]."
    )
    steps_first: int = Field(
        3000, ge=1, description="Optimiser steps of the first training, from scratch."
    )
    steps_warm: int = Field(
        200,
        ge=1,
        description="Optimiser steps of every later retraining, warm-started.",
    )
    lr_warm: float = Field(
        5.0e-4, gt=0, description="Learning rate of the warm-started retrainings."
    )
    lags_days: list[float] = Field(
        default_factory=lambda: [1.0, 3.0],
        description="Fixed-lag smoother outputs [d]; each lag L adds the bridge 'lag<L>'.",
    )

    @field_validator("lags_days")
    @classmethod
    def _positive_lags(cls, value: list[float]) -> list[float]:
        if any(not lag > 0 for lag in value):
            raise ValueError("every lag must be positive")
        if len(set(value)) != len(value):
            raise ValueError("lags must be distinct")
        return value


class PinnTrainSettings(SettingsModel):
    """Optimisation of one window training, the tunable part of
    :class:`~pyadm1ode_estimation.estimation.pinn.train.TrainConfig`."""

    model_config = STRICT

    steps: int = Field(
        3000, ge=1, description="Optimiser steps of a training from scratch."
    )
    lr: float = Field(2.0e-3, gt=0, description="Learning rate of Adam.")
    lambda_phys: float = Field(
        1.0, ge=0, description="Weight of the physics residual in the loss [-]."
    )
    lambda_ic: float = Field(
        1.0, ge=0, description="Weight of the initial-state prior in the loss [-]."
    )
    lambda_kinetics_prior: float = Field(
        1.0,
        ge=0,
        description="Weight of the lognormal prior on estimated kinetic log-factors [-].",
    )
    lambda_greybox: float = Field(
        1.0, ge=0, description="L2 penalty on the learned grey-box rate correction [-]."
    )


class PinnSettings(SettingsModel):
    """Settings of PINN v2 in the causal rolling window (``pinn``).

    Attributes:
        arch: Architecture name as :meth:`ArchConfig.parse` reads it; stored in
            its canonical form.
        bridge: Trajectory returned between two retrainings.
        roll: The rolling window.
        train: Optimisation of one window training.
    """

    model_config = STRICT

    arch: str = Field(
        "d4_w128_tanh_ff4",
        description="Architecture name, tokens in any order, e.g. 'd4_w128_silu_ff4_blockheads'; see ArchConfig.parse.",
    )
    bridge: str = Field(
        "hold",
        description="Trajectory between retrainings: 'hold', 'adm1' or 'lag<L>' for a lag L of roll.lags_days.",
    )
    roll: PinnRollSettings = Field(
        default_factory=PinnRollSettings, description="The rolling window."
    )
    train: PinnTrainSettings = Field(
        default_factory=PinnTrainSettings, description="Optimisation of one training."
    )

    @field_validator("arch")
    @classmethod
    def _parse_arch(cls, value: str) -> str:
        from ..estimation.pinn.model import ArchConfig  # imports torch

        try:
            return ArchConfig.parse(value).name
        except ValueError as exc:
            raise ValueError(f"not an architecture name: {exc}") from None

    @model_validator(mode="after")
    def _known_bridge(self) -> PinnSettings:
        allowed = ["hold", "adm1"] + [f"lag{lag:g}" for lag in self.roll.lags_days]
        if self.bridge not in allowed:
            raise ValueError(f"bridge {self.bridge!r} is none of {allowed}")
        return self


# ----------------------------------------------------------------------
# GRU observer (PINN B)
# ----------------------------------------------------------------------
ObserverTrainSettings = parameter_model(
    ObserverEstimator.train,
    "ObserverTrainSettings",
    exclude=("self", "data"),
    doc="Hyperparameters of :meth:`ObserverEstimator.train`; the published PINN B recipe by default.",
)


class ObserverSettings(SettingsModel):
    """Settings of the trained GRU observer (``observer``).

    Attributes:
        checkpoint: File the network is loaded from, written by
            :meth:`ObserverEstimator.save`.
        train: Hyperparameters of the next training, see
            :func:`~pyadm1ode_estimation.settings.train_observer_from_settings`.
    """

    model_config = STRICT

    checkpoint: Path = Field(
        DEFAULT_OBSERVER_CHECKPOINT,
        description="Checkpoint file of the trained observer (ObserverEstimator.save).",
    )
    train: ObserverTrainSettings = Field(  # type: ignore[valid-type]
        default_factory=ObserverTrainSettings,
        description="Hyperparameters of ObserverEstimator.train.",
    )


class OnlineObserverSettings(SettingsModel):
    """Sliding-window driver of the online observer, the keyword options of
    :class:`~pyadm1ode_estimation.estimation.observer.online.SlidingWindowObserver`."""

    model_config = STRICT

    window_hours: float = Field(
        48.0, gt=0, le=24 * 365, description="Length of the sliding window [h]."
    )
    dt_hours: float = Field(1.0, gt=0, le=24, description="Measurement interval [h].")
    finetune_every: int = Field(
        0, ge=0, description="Fine-tune every this many steps; 0 disables fine-tuning."
    )
    finetune_epochs: int = Field(
        30, ge=1, le=10_000, description="Epochs per fine-tuning."
    )
    finetune_lr: float = Field(
        1.0e-4, gt=0, le=1.0, description="Learning rate of the fine-tuning."
    )
    min_steps: int | None = Field(
        None,
        ge=1,
        description="Buffered steps before the first fine-tuning; null: half the window.",
    )
    mc_samples: int = Field(
        1,
        ge=1,
        le=1000,
        description="MC-dropout passes for the uncertainty band; 1: none.",
    )
    feed_aware: bool = Field(
        True,
        description="Rescale the physics feed of the fine-tuning to the window's live feed.",
    )
    nominal_feed_sum: float | None = Field(
        None,
        gt=0,
        description="Total feed the network was trained at [m3/d]; null: the window's mean feed.",
    )

    @model_validator(mode="after")
    def _window_holds_steps(self) -> OnlineObserverSettings:
        steps = max(1, round(self.window_hours / self.dt_hours))
        if self.min_steps is not None and self.min_steps > steps:
            raise ValueError(
                f"min_steps {self.min_steps} exceeds the {steps} steps of the window"
            )
        return self


# ----------------------------------------------------------------------
# All settings
# ----------------------------------------------------------------------
class EstimationSettings(SettingsModel):
    """Everything about an estimator that may be changed through an API.

    Attributes:
        estimator: Which estimator :func:`~pyadm1ode_estimation.settings.build_estimator_from_settings` builds.
        ukf: Settings of the UKF.
        pinn: Settings of PINN v2.
        observer: Settings of the GRU observer.
        online_observer: Settings of the sliding-window driver of the observer.
    """

    model_config = STRICT

    estimator: Literal["ukf", "pinn", "observer"] = Field(
        "ukf", description="The estimator that is built."
    )
    ukf: UkfSettings = Field(
        default_factory=UkfSettings, description="Settings of the UKF."
    )
    pinn: PinnSettings = Field(
        default_factory=PinnSettings, description="Settings of PINN v2."
    )
    observer: ObserverSettings = Field(
        default_factory=ObserverSettings, description="Settings of the GRU observer."
    )
    online_observer: OnlineObserverSettings = Field(
        default_factory=OnlineObserverSettings,
        description="Settings of the online observer driver.",
    )

    @classmethod
    def prepare_patch(
        cls, document: dict[str, Any], patch: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Reset the theta when the UKF variant changes.

        The reference theta is tuned per variant. A patch that changes
        ``ukf.variant`` without naming ``ukf.theta`` therefore gets the
        reference theta of the new variant instead of keeping the old one.
        """
        ukf_patch = patch.get("ukf")
        if (
            isinstance(ukf_patch, Mapping)
            and "variant" in ukf_patch
            and "theta" not in ukf_patch
        ):
            current = document.get("ukf", {})
            if ukf_patch["variant"] != current.get("variant"):
                document["ukf"] = {**current, "theta": None}
        return document


__all__ = [
    "EstimationSettings",
    "ObserverSettings",
    "ObserverTrainSettings",
    "OnlineObserverSettings",
    "PinnRollSettings",
    "PinnSettings",
    "PinnTrainSettings",
    "ThetaSettings",
    "UkfSettings",
    "available_sensors",
    "load_theta",
]
