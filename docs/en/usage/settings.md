# Settings through an API

`pyadm1ode_estimation.settings` exposes what a user or a service above this
package (REST, MCP, a control room) may change on an estimator without
touching code. It is built on the settings framework of
[`pyadm1.settings`](https://dgaida.github.io/PyADM1ODE/latest/), which every
PyADM1ODE package uses the same way: one validated root model, `read_settings`
and `apply_settings` for a running object, a versioned service that takes
merge-patch changes, and a bound object that follows the newest version.

```python
from pyadm1ode_estimation.settings import (
    EstimationSettings, SettingsService, InMemorySettingsStore,
    BoundEstimator, read_settings,
)

service = SettingsService(InMemorySettingsStore(EstimationSettings), initial=read_settings(est))
service.apply({"ukf": {"variant": "adcore", "alpha": 0.5}}, author="tyn", reason="Core only")
BoundEstimator(est, service).run(series)      # syncs to version 2, then filters
```

## The settings model

`EstimationSettings` is a Pydantic model with strict validation: unknown
fields are rejected, every field carries a description and bounds, and
`describe()` gives the JSON schema a client shows or validates against.

| Part | Covers | Takes effect |
| --- | --- | --- |
| `estimator` | `"ukf"`, `"pinn"` or `"observer"`: which one `build_estimator_from_settings` builds | on build |
| `ukf` | `variant` (`full`, `adcore`, `adcore_vfa`), `theta`, `fostac_every_days`, `prune`, the sigma-point parameters `alpha`, `beta`, `kappa`, `gamma_override`, `sensor_noise` per built-in sensor, `initial_uncertainty_relative`, `process_noise_scale` | next `run()`: the runner is rebuilt |
| `ukf.theta` | the Q/R/P0 parameters of the filter tuning, see below; `null` loads the shipped CMA-ES reference of the variant | next `run()` |
| `pinn` | `arch` (an `ArchConfig` name such as `d4_w128_silu_ff4`), `bridge` (`hold`, `adm1`, `lag<L>`), the rolling window `roll` and the training options `train` | next `run()` |
| `observer` | `checkpoint` of the trained GRU observer and the `train` hyperparameters of `ObserverEstimator.train` | checkpoint: the network is reloaded; `train`: next training |
| `online_observer` | the keyword options of `SlidingWindowObserver` (`window_hours`, `finetune_every`, `mc_samples`, ...) | on `build_online_observer` |

The defaults equal what the estimators use today, so `EstimationSettings()`
describes the shipped reference UKF. `available_sensors()` lists the names
`ukf.sensor_noise` accepts; their default noise is the single table
`quickstart.DEFAULT_SENSOR_NOISE_STD`, the same the plain `build_ukf` uses.
`available_estimators()` and `describe_estimator(name)` give a client the names
and the schema of each part.

## Read, apply, build

```python
from pyadm1ode_estimation.settings import read_settings, apply_settings, build_estimator_from_settings

settings = read_settings(est)                          # what the estimator runs with now
changed = EstimationSettings.from_document({**settings.to_document(), "ukf": {"variant": "adcore"}})
apply_settings(est, changed)                          # same object, new runner
other = build_estimator_from_settings(changed, dataset)   # a new estimator
```

The estimators are mutable dataclasses, so `apply_settings` sets their fields.
The UKF rebuilds its `UkfRunner`, which is cheap: the plant is built per run.
The PINN swaps its `ArchConfig`, `TrainConfig` and `RollingConfig`. The
observer reloads its network when `observer.checkpoint` names another file than
the one it was loaded from; its training hyperparameters cannot be applied to a
trained network and are consumed by `train_observer_from_settings(settings,
data)`. `build_online_observer(settings, observer, obs_model, feat_mean,
feat_std)` constructs the `SlidingWindowObserver` from `online_observer`.

A settings document whose `estimator` names another kind than the object is
rejected by `apply_settings`; a running UKF cannot turn into a PINN. Build the
other estimator with `build_estimator_from_settings`.

## Theta, validated

`ThetaSettings` is the validated form of the filter tuning's `theta`: `q_scale`
per state block (checked against `BLOCK_INDICES` or the given `q_groups`),
`q_diag` and `std_scale` with exactly 41 entries, `r_diag` per observation
channel, `process_noise_scale`, `r_scale`, `p0_scale`, `fos_noise`,
`tac_noise`, plus `sigma_hi` and `gamma` as bookkeeping of the sigma fit. The
filter runners validate every theta they get through it, so a dict with an
unknown key or a vector of the wrong length now fails with a message that names
the field instead of being ignored or failing inside the filter.

```python
from pyadm1ode_estimation.settings import load_theta

theta = load_theta("results/cmaes_full_winner.json")   # the "theta" key of a tuning result
theta.to_theta()                                       # the plain dict the runners take
```

`reference_theta(variant)` of the estimator registry reads the shipped
references through `load_theta`. Changing `ukf.variant` through the service
without naming `ukf.theta` resets the theta to `null`, i.e. to the reference of
the new variant, because the references are tuned per variant.

## The service: versions, merge patch, rollback

`SettingsService` is the one place where settings change. A change is a JSON
merge patch (RFC 7396) on the current settings: only the fields that change,
nested like the settings, `null` removes a field so it falls back to its
default. Every change is validated and stored as a new, complete version with
author and reason; nothing is overwritten.

```python
from pyadm1ode_estimation.settings import JsonlSettingsStore, SettingsService

service = SettingsService(JsonlSettingsStore("settings/history.jsonl", EstimationSettings), initial=read_settings(est))
service.describe()                                       # JSON schema
service.changes({"ukf": {"sensor_noise": {"q_gas": 20.0}}})   # what would change, checked
v2 = service.apply({"ukf": {"sensor_noise": {"q_gas": 20.0}}}, author="tyn", reason="Noisy meter")
service.history()                                        # all versions
service.diff(1, 2)                                       # [ukf.sensor_noise.q_gas: None -> 20.0]
service.rollback(1, author="tyn", reason="Meter fixed")  # version 3 with the content of 1
```

`apply(..., expected_version=n)` refuses a change made against a stale version,
so two clients cannot overwrite each other unnoticed. The `JsonlSettingsStore`
keeps one JSON line per version in a file that only grows; the
`InMemorySettingsStore` is for tests. This package has no guard file: the
service checks nothing beyond the model (`Guards.none()`).

`BoundEstimator(est, service)` wraps `run` and `run_many` so they sync to the
newest version first; `sync()` applies a version only once, and `versions_used`
records which version each call used.

## What is not a setting

- The **dataset** (`EstimatorDataset`, its `meta`, the series) and the plant it  
  describes: an estimator is built for a dataset.  
- The **checkpoint content** and the training data of the learned estimators;  
  only the checkpoint path and the recipe of the next training are settings.  
- The **filter internals**: sigma-point algebra, constraint handling, the  
  warm-up and the FOS/TAC model. They are code, tuned through `theta`.  
- The **state-vector and observation specs** of a hand-built UKF  
  (`adm1da_full_spec`, `ObservationModel`); the settings cover the estimators
  of the registry.
