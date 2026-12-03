# PyADM1ODE_estimation

State estimation framework for PyADM1ODE biogas plant models.

[![Version](https://img.shields.io/github/v/tag/dgaida/PyADM1ODE_estimate?label=version)](https://github.com/dgaida/PyADM1ODE_estimate/tags)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code Quality](https://github.com/dgaida/PyADM1ODE_estimate/actions/workflows/lint.yml/badge.svg)](https://github.com/dgaida/PyADM1ODE_estimate/actions/workflows/lint.yml)
[![Tests](https://github.com/dgaida/PyADM1ODE_estimate/actions/workflows/tests.yml/badge.svg)](https://github.com/dgaida/PyADM1ODE_estimate/actions/workflows/tests.yml)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://github.com/dgaida/PyADM1ODE_estimate/graphs/commit-activity)
![Last commit](https://img.shields.io/github/last-commit/dgaida/PyADM1ODE_estimate)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://dgaida.github.io/PyADM1ODE_estimate/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

This repository implements advanced state estimation algorithms for the Anaerobic Digestion Model No. 1 (ADM1), focusing on agricultural biogas plants.

## Project Goals

This project is part of a research initiative (AP 4.2 - AP 4.4) to develop and compare different state estimation approaches:

* **AP 4.2: Unscented Kalman Filter (UKF)**: Implementation of a UKF that estimates the plant state as a probability distribution using the mechanistic ADM1 model.  
* **AP 4.3: Deep Learning Ensemble**: Training an ensemble of deep neural networks to predict the state based on historical measurement data and substrate mixtures. Each network represents a possible reality, providing a distribution of predictions.  
* **AP 4.4: Comparison and Fusion**: Benchmarking both approaches regarding speed and accuracy. Implementation of a fusion algorithm using **Covariance Intersection** to combine both estimates.  

## Project Structure

```text
PyADM1ODE_estimation/
├── pyadm1ode_estimation/       # Main package
│   ├── estimation/             # Estimation algorithms
│   │   ├── base.py             # StateEstimator protocol + EstimationStep
│   │   ├── state_vector.py     # StateChannel / StateVectorSpec
│   │   ├── process_model.py    # ADM1ProcessModel (pyadm1 propagator)
│   │   ├── observation_model.py# ObservationChannel / ObservationModel
│   │   ├── specs.py            # State blocks, observability groups
│   │   ├── calibration.py      # Post-hoc uncertainty calibration
│   │   ├── twin.py             # Twin-experiment helpers
│   │   ├── filters/            # sr_ukf.py, constrained_ukf.py, parallel_ukf.py
│   │   ├── filter_tuning/      # Tune Q/R/P0/sigma of the filters (see its README)
│   │   ├── pinn/               # PINN v2: collocation trajectory network, rolling window
│   │   ├── observer/           # PINN B: GRU observer + dataset adapter
│   │   ├── estimators.py       # Registry: ukf | pinn | observer
│   │   ├── reference/          # Shipped UKF theta + observer checkpoint
│   │   └── fusion/             # Fusion algorithms (Covariance Intersection)
│   ├── artifacts/              # Handoff artifacts (calibration → estimation)
│   ├── example_plants/         # Reference plant definitions
│   ├── io/                     # Sensor definitions and sources
│   └── utils/                  # Utility functions
├── datasets/                   # benchmark (train/test + tooling)
├── experiments/                # Standalone studies (observability, PINN v2, observer, twin)
├── docs/                       # Documentation (MkDocs, bilingual)
├── tests/                      # Unit and integration tests
├── README.md
├── pyproject.toml
└── requirements.txt
```

## Installation

```bash
# Clone the repository
git clone https://github.com/dgaida/PyADM1ODE_estimation.git
cd PyADM1ODE_estimation

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

Note: This package requires [PyADM1ODE](https://github.com/dgaida/PyADM1ODE) to be installed.

### Running the filter tuning on another machine

The CMA-ES tuning of the UKF noise parameters is CPU-bound and takes one to three days, so it
is usually run on a dedicated machine, one variant per machine:

```bash
pip install -r requirements.txt && pip install -e . && pip install cma

python -m pyadm1ode_estimation.estimation.filter_tuning.tune_filter cmaes \
    --variant full --days 60 --sigma-per 1 --score-per 1 \
    --popsize 8 --gens 8 --patience 3 --val-per 5 --top-k 5 \
    --objective accuracy --jobs 30 --email you@example.org
```

See **[TUNING.md](TUNING.md)** for the full runbook: what every option means, how to run it
detached, how to enable the e-mail report, expected runtimes and the known pitfalls.

## Usage

### Unscented Kalman Filter

```python
from pyadm1ode_estimation.estimation import (
    StateChannel, StateVectorSpec,
    ADM1ProcessModel, ObservationChannel, ObservationModel,
)
from pyadm1ode_estimation.estimation.filters import UnscentedKalmanFilter

# 1. Declare what to estimate (indices refer to the 41-state ADM1da vector).
spec = StateVectorSpec(digester_id="primary", channels=[
    StateChannel("S_ac",  kind="adm1", adm1_index=6,  initial=0.1,
                 initial_std=0.3, process_noise_std=0.5),
    StateChannel("X_ac",  kind="adm1", adm1_index=27, initial=1.2,
                 initial_std=0.3, process_noise_std=0.1),
    StateChannel("Q_solid", kind="input_flow", input_substrate_index=0,
                 initial=35.0, initial_std=5.0, process_noise_std=0.5,
                 drift_model="ou", ou_mean=35.0, ou_theta=0.1,
                 lower=0.0, upper=80.0),
])

# 2. Wrap a pyadm1 BiogasPlant.
process = ADM1ProcessModel(plant, spec)
obs = ObservationModel(channels=[...])
ukf = UnscentedKalmanFilter(process, obs, spec)

# 3. Run the predict/update loop.
for t, y in measurements:
    ukf.predict(dt=1/24)
    step = ukf.update(y, t=t)
```

### Calibration handoff

```python
from pyadm1ode_estimation.artifacts import load_artifact, apply_to_plant
artifact = load_artifact("calibrated/plant_2026-05-14.yaml")
plant = build_plant(schema)            # your own plant builder
apply_to_plant(artifact, plant, strict=True)
```

### Settings through an API

Everything a user may change on an estimator is one validated settings model with
versions, merge-patch changes and rollback (see `docs/*/usage/settings.md`):

```python
from pyadm1ode_estimation.settings import EstimationSettings, SettingsService, InMemorySettingsStore, BoundEstimator, read_settings

service = SettingsService(InMemorySettingsStore(EstimationSettings), initial=read_settings(est))
service.apply({"ukf": {"variant": "adcore", "sensor_noise": {"q_gas": 20.0}}}, author="tyn", reason="Noisy meter")
bound = BoundEstimator(est, service)
traj = bound.run(series)          # syncs to the newest version first
service.rollback(1, author="tyn", reason="Meter fixed")
```

## Documentation

Full documentation is built with MkDocs Material and published via GitHub Pages with a German/English language switcher and versioning via `mike`:

[**dgaida.github.io/PyADM1ODE_estimate**](https://dgaida.github.io/PyADM1ODE_estimate/)

Local sources live under [`docs/de/`](docs/de/) (default) and [`docs/en/`](docs/en/). Build locally:

```bash
pip install -e ".[docs]"
mkdocs serve
```

Key pages:

* [Home (DE)](docs/de/index.md) · [Home (EN)](docs/en/index.md)  
* [Getting started (DE)](docs/de/getting-started.md) · [Getting started (EN)](docs/en/getting-started.md)  
* [UKF in practice](docs/de/usage/ukf.md) · [Calibration artifact](docs/de/usage/calibration_artifact.md)  
* [Observability — Literature review (DE)](docs/de/observability/literature_review.md) · [(EN)](docs/en/observability/literature_review.md)  
* [Examples — methodology](docs/de/examples/index.md)  
* [ADM1da model overview](docs/de/theory/adm1.md)  

## Citation

If you use PyADM1ODE_estimation in your research, please cite:

```bibtex
@software{pyadm1_estimation,
  author = {Nordhoff, Tim Yago and Gaida, Daniel},
  title = {PyADM1ODE\_estimation: State Estimation for Biogas Plant Models},
  year = {2026},
  url = {https://github.com/dgaida/PyADM1ODE_estimate}
}
```

## License

This project is licensed under the MIT License.
