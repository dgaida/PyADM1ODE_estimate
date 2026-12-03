"""Settings of the estimators that may be changed through an API.

Built on the framework of :mod:`pyadm1.settings`, which every PyADM1ODE
package uses the same way:

- :class:`EstimationSettings` validates, converts to and from JSON and
  describes itself; :class:`ThetaSettings` is the validated form of the
  filter tuning's ``theta``,
- :func:`read_settings` / :func:`apply_settings` move values between the
  settings and a running estimator, :func:`build_estimator_from_settings`
  builds a new one,
- :class:`SettingsService` on a store keeps versions with author and reason,
  takes merge-patch changes and rolls back; this package has no guard file,
  so the service checks nothing beyond the model,
- :class:`BoundEstimator` keeps an estimator on the newest version.

Example:
    >>> from pyadm1ode_estimation.settings import *
    >>> service = SettingsService(InMemorySettingsStore(EstimationSettings), initial=read_settings(est))
    >>> service.apply({"ukf": {"variant": "adcore"}}, author="tyn", reason="Core only")
    >>> BoundEstimator(est, service).run(series)
"""

from pyadm1.settings import (
    Guards,
    InMemorySettingsStore,
    JsonlSettingsStore,
    SettingsBound,
    SettingsChange,
    SettingsConflictError,
    SettingsService,
    SettingsValidationError,
    SettingsVersion,
)

from .estimator import (
    BoundEstimator,
    apply_settings,
    available_estimators,
    build_estimator_from_settings,
    build_online_observer,
    describe_estimator,
    read_settings,
    train_observer_from_settings,
)
from .models import (
    EstimationSettings,
    ObserverSettings,
    ObserverTrainSettings,
    OnlineObserverSettings,
    PinnRollSettings,
    PinnSettings,
    PinnTrainSettings,
    ThetaSettings,
    UkfSettings,
    available_sensors,
    load_theta,
)

__all__ = [
    "BoundEstimator",
    "EstimationSettings",
    "Guards",
    "InMemorySettingsStore",
    "JsonlSettingsStore",
    "ObserverSettings",
    "ObserverTrainSettings",
    "OnlineObserverSettings",
    "PinnRollSettings",
    "PinnSettings",
    "PinnTrainSettings",
    "SettingsBound",
    "SettingsChange",
    "SettingsConflictError",
    "SettingsService",
    "SettingsValidationError",
    "SettingsVersion",
    "ThetaSettings",
    "UkfSettings",
    "apply_settings",
    "available_estimators",
    "available_sensors",
    "build_estimator_from_settings",
    "build_online_observer",
    "describe_estimator",
    "load_theta",
    "read_settings",
    "train_observer_from_settings",
]
