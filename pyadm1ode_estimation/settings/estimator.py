"""Reading settings from estimators, applying them, building estimators from them.

The estimators are mutable dataclasses, so most settings are applied by setting
their fields: the UKF rebuilds its runner (cheap, the plant is built per run),
the PINN swaps its configuration objects. The observer's network is reloaded
when the checkpoint changes; its training hyperparameters only act on the next
training (:func:`train_observer_from_settings`).

Example:
    >>> service = SettingsService(InMemorySettingsStore(EstimationSettings), initial=read_settings(est))
    >>> bound = BoundEstimator(est, service)
    >>> service.apply({"ukf": {"variant": "adcore"}}, author="tyn", reason="Core only")
    >>> bound.run(series)        # syncs first, then filters with the core variant
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pyadm1.settings import SettingsBound, SettingsService

from ..estimation.estimators import (
    DEFAULT_OBSERVER_CHECKPOINT,
    ESTIMATOR_NAMES,
    Estimator,
    ObserverEstimator,
    PinnEstimator,
    UkfEstimator,
    reference_theta,
)
from ..estimation.filter_tuning.datasets import EstimatorDataset
from .models import (
    EstimationSettings,
    ObserverSettings,
    ObserverTrainSettings,
    PinnRollSettings,
    PinnSettings,
    PinnTrainSettings,
    ThetaSettings,
    UkfSettings,
)

#: Settings part per estimator name.
_PARTS: dict[str, type] = {
    "ukf": UkfSettings,
    "pinn": PinnSettings,
    "observer": ObserverSettings,
}
_ROLL_FIELDS = ("window_days", "cadence_hours", "steps_first", "steps_warm", "lr_warm")
_UKF_FIELDS = (
    "variant",
    "prune",
    "alpha",
    "beta",
    "kappa",
    "gamma_override",
    "initial_uncertainty_relative",
    "process_noise_scale",
)


def _name_of(estimator: Any) -> str:
    for name, cls in (
        ("ukf", UkfEstimator),
        ("pinn", PinnEstimator),
        ("observer", ObserverEstimator),
    ):
        if isinstance(estimator, cls):
            return name
    raise TypeError(
        f"{type(estimator).__name__} is not one of the estimators {ESTIMATOR_NAMES}"
    )


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------
def read_settings(estimator: Estimator) -> EstimationSettings:
    """The current settings of an estimator.

    The parts of the other estimators keep their defaults. For a UKF, the
    theta is the one the estimator runs with, i.e. the loaded reference and
    never ``None``.

    Args:
        estimator: A :class:`UkfEstimator`, :class:`PinnEstimator` or :class:`ObserverEstimator`.

    Returns:
        Its settings.

    Raises:
        TypeError: For another object.
    """
    name = _name_of(estimator)
    if name == "ukf":
        part: Any = UkfSettings(
            theta=ThetaSettings.from_document(estimator.theta or {}),
            fostac_every_days=estimator.fostac_every_days,
            sensor_noise=dict(estimator.sensor_noise or {}),
            **{field: getattr(estimator, field) for field in _UKF_FIELDS},
        )
    elif name == "pinn":
        cfg = estimator.cfg
        part = PinnSettings(
            arch=estimator.arch.name,
            bridge=estimator.bridge,
            roll=PinnRollSettings(
                lags_days=list(estimator.roll.lags_days),
                **{field: getattr(estimator.roll, field) for field in _ROLL_FIELDS},
            ),
            train=PinnTrainSettings(
                **{
                    field: getattr(cfg, field)
                    for field in PinnTrainSettings.model_fields
                }
            ),
        )
    else:
        recipe = {
            k: v
            for k, v in estimator.recipe.items()
            if k in ObserverTrainSettings.model_fields
        }
        part = ObserverSettings(
            checkpoint=estimator.checkpoint or DEFAULT_OBSERVER_CHECKPOINT,
            train=ObserverTrainSettings(**recipe),
        )
    return EstimationSettings(estimator=name, **{name: part})


# ----------------------------------------------------------------------
# Applying
# ----------------------------------------------------------------------
def _ukf_fields(settings: UkfSettings) -> dict[str, Any]:
    """Constructor arguments of :class:`UkfEstimator` for UKF settings."""
    return {
        **{field: getattr(settings, field) for field in _UKF_FIELDS},
        "theta": None if settings.theta is None else settings.theta.to_theta(),
        "fostac_every_days": settings.fostac_every_days,
        "sensor_noise": dict(settings.sensor_noise) or None,
    }


def apply_settings(
    estimator: Estimator,
    settings: EstimationSettings,
    runtime: Mapping[str, Any] | None = None,
) -> None:
    """Put settings into a running estimator.

    - :class:`UkfEstimator`: every field is set and the runner is rebuilt; the
      next :meth:`run` uses the new filter. A ``theta`` of ``None`` loads the
      reference theta of the variant.
    - :class:`PinnEstimator`: architecture, bridge, rolling window and training
      options are replaced; the next :meth:`run` trains with them.
    - :class:`ObserverEstimator`: the network is reloaded when
      ``observer.checkpoint`` differs from the file the estimator was loaded
      from. The training hyperparameters cannot be applied to a trained
      network; they act on the next :func:`train_observer_from_settings`.

    Args:
        estimator: The estimator; it must be the kind ``settings.estimator`` names.
        settings: The settings.
        runtime: Unused; present so every package's ``apply_settings`` has the
            same signature.

    Raises:
        ValueError: If ``settings.estimator`` names another kind of estimator;
            build that one with :func:`build_estimator_from_settings`.
        TypeError: For an object that is not an estimator.
    """
    name = _name_of(estimator)
    if settings.estimator != name:
        raise ValueError(
            f"The settings ask for the {settings.estimator!r} estimator, this object is a {type(estimator).__name__}; "
            "build it with build_estimator_from_settings."
        )
    if name == "ukf":
        for field, value in _ukf_fields(settings.ukf).items():
            setattr(estimator, field, value)
        if estimator.theta is None:
            estimator.theta, reference_interval = reference_theta(estimator.variant)
            if estimator.fostac_every_days is None:
                estimator.fostac_every_days = reference_interval
        estimator.rebuild_runner()
    elif name == "pinn":
        from ..estimation.pinn.model import ArchConfig

        part = settings.pinn
        estimator.arch = ArchConfig.parse(part.arch)
        estimator.bridge = part.bridge
        estimator.roll = dataclasses.replace(
            estimator.roll,
            lags_days=tuple(part.roll.lags_days),
            **{field: getattr(part.roll, field) for field in _ROLL_FIELDS},
        )
        estimator.cfg = dataclasses.replace(estimator.cfg, **part.train.model_dump())
    else:
        path = Path(settings.observer.checkpoint)
        if estimator.checkpoint is None or Path(estimator.checkpoint) != path:
            loaded = ObserverEstimator.load(path)
            for field in (
                "net",
                "feature_spec",
                "feat_mean",
                "feat_std",
                "recipe",
                "checkpoint",
            ):
                setattr(estimator, field, getattr(loaded, field))
            estimator.ctx = {**loaded.ctx, "meta": estimator.ctx.get("meta", {})}


# ----------------------------------------------------------------------
# Building
# ----------------------------------------------------------------------
def build_estimator_from_settings(
    settings: EstimationSettings, dataset: EstimatorDataset
) -> Estimator:
    """Build the estimator ``settings.estimator`` names, configured by its settings part.

    Args:
        settings: The settings.
        dataset: Supplies ``meta`` (plant, substrates, sensors) and, for the
            PINN, the training split its priors are fitted on.

    Returns:
        The estimator; ``read_settings`` of it gives back the settings.
    """
    name = settings.estimator
    if name == "ukf":
        return UkfEstimator(dataset, **_ukf_fields(settings.ukf))
    if name == "pinn":
        estimator = PinnEstimator(dataset, bridge=settings.pinn.bridge)
        apply_settings(estimator, settings)
        return estimator
    return ObserverEstimator.load(settings.observer.checkpoint, dataset)


def train_observer_from_settings(
    settings: EstimationSettings, data: Any
) -> tuple[ObserverEstimator, Any]:
    """Train the GRU observer with the hyperparameters of ``settings.observer.train``.

    Args:
        settings: The settings.
        data: The :class:`~pyadm1ode_estimation.estimation.observer.adapter.PinnData` to train on.

    Returns:
        ``(estimator, PretrainResult)``, see :meth:`ObserverEstimator.train`.
    """
    return ObserverEstimator.train(data, **settings.observer.train.model_dump())


def build_online_observer(
    settings: EstimationSettings,
    observer: Any,
    obs_model: Any,
    feat_mean: Any,
    feat_std: Any,
    finetune_kwargs: dict | None = None,
):
    """Build the :class:`SlidingWindowObserver` configured by ``settings.online_observer``.

    Args:
        settings: The settings.
        observer: A pre-trained :class:`~pyadm1ode_estimation.estimation.observer.model.Adm1Observer`,
            e.g. ``estimator.net`` of an :class:`ObserverEstimator`.
        obs_model: The differentiable observation model of the fine-tuning loss.
        feat_mean: Feature normalisation of the training data (measurements first, then feed).
        feat_std: Feature normalisation of the training data.
        finetune_kwargs: Extra keyword arguments of the fine-tuning, e.g. ``lambda_phys``.

    Returns:
        The driver; ``step(measurement, feed)`` gives the current estimate.
    """
    from ..estimation.observer.online import SlidingWindowObserver

    return SlidingWindowObserver(
        observer,
        obs_model,
        feat_mean,
        feat_std,
        finetune_kwargs=finetune_kwargs,
        **settings.online_observer.model_dump(),
    )


# ----------------------------------------------------------------------
# Describing
# ----------------------------------------------------------------------
def available_estimators() -> list[str]:
    """Names :func:`build_estimator_from_settings` accepts."""
    return list(ESTIMATOR_NAMES)


def describe_estimator(name: str) -> dict[str, Any]:
    """Name, description and JSON schema of the settings part of one estimator.

    Args:
        name: One of :func:`available_estimators`.

    Returns:
        ``{"name", "description", "parameters"}``; ``parameters`` is the JSON schema of its settings part.

    Raises:
        KeyError: For an unknown name.
    """
    if name not in _PARTS:
        raise KeyError(f"unknown estimator {name!r}; known: {available_estimators()}")
    part = _PARTS[name]
    description = (part.__doc__ or "").strip().splitlines()[0]
    return {"name": name, "description": description, "parameters": part.describe()}


# ----------------------------------------------------------------------
# Binding
# ----------------------------------------------------------------------
class BoundEstimator(SettingsBound[EstimationSettings]):
    """An estimator that follows the newest settings of a service.

    ``run`` and ``run_many`` sync first, so every estimate uses the newest
    version; everything else is passed to the estimator.

    Args:
        estimator: The estimator.
        service: Source of the settings.
        runtime: Unused by :func:`apply_settings`; kept for the common signature.
    """

    def __init__(
        self,
        estimator: Estimator,
        service: SettingsService[EstimationSettings],
        runtime: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(estimator, service, apply_settings, runtime)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Sync, then :meth:`run` of the estimator."""
        self.versions_used.append(self.sync())
        return self.target.run(*args, **kwargs)

    def run_many(self, *args: Any, **kwargs: Any) -> Any:
        """Sync, then :meth:`run_many` of the estimator (UKF only)."""
        self.versions_used.append(self.sync())
        return self.target.run_many(*args, **kwargs)


__all__ = [
    "BoundEstimator",
    "apply_settings",
    "available_estimators",
    "build_estimator_from_settings",
    "build_online_observer",
    "describe_estimator",
    "read_settings",
    "train_observer_from_settings",
]
