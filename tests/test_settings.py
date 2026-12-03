"""Estimation settings: validation, reading and applying, building, service and binding.

Nothing here trains or filters. The UKF is only built (its runner holds the
configuration; the plant is built per run), and the one runner call is cut off
at ``build_ukf`` to check what the runner passes to it.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pyadm1ode_estimation.estimation.estimators import (
    DEFAULT_OBSERVER_CHECKPOINT,
    ESTIMATOR_NAMES,
    REFERENCE_DIR,
    ObserverEstimator,
    PinnEstimator,
    UkfEstimator,
    reference_theta,
)
from pyadm1ode_estimation.estimation.filter_tuning import filter_runners as fr
from pyadm1ode_estimation.estimation.filter_tuning.datasets import (
    DEFAULT_BENCHMARK_DIR,
    EstimatorDataset,
)
from pyadm1ode_estimation.estimation.quickstart import DEFAULT_SENSOR_NOISE_STD
from pyadm1ode_estimation.estimation.specs import BLOCK_INDICES
from pyadm1ode_estimation.settings import (
    BoundEstimator,
    EstimationSettings,
    InMemorySettingsStore,
    JsonlSettingsStore,
    ObserverTrainSettings,
    OnlineObserverSettings,
    PinnSettings,
    SettingsService,
    SettingsValidationError,
    ThetaSettings,
    UkfSettings,
    apply_settings,
    available_estimators,
    available_sensors,
    build_estimator_from_settings,
    describe_estimator,
    load_theta,
    read_settings,
)

_META = DEFAULT_BENCHMARK_DIR / "meta.json"
needs_meta = pytest.mark.skipif(not _META.exists(), reason="benchmark meta not present")
REFERENCE_FILES = sorted(REFERENCE_DIR.glob("cmaes_*_winner.json"))


@pytest.fixture(scope="module")
def dataset() -> EstimatorDataset:
    if not _META.exists():
        pytest.skip("benchmark meta not present")
    meta = json.loads(_META.read_text(encoding="utf-8"))
    return EstimatorDataset("benchmark", meta, pool=[], test=[])


@pytest.fixture
def ukf(dataset) -> UkfEstimator:
    return UkfEstimator(dataset)


# ---------------------------------------------------------------------------
# Theta
# ---------------------------------------------------------------------------
class TestTheta:
    def test_vector_lengths(self):
        with pytest.raises(SettingsValidationError, match="q_diag needs exactly 41"):
            ThetaSettings.from_document({"q_diag": [1e-4] * 40})
        with pytest.raises(SettingsValidationError, match="std_scale"):
            ThetaSettings.from_document({"std_scale": [1.0] * 42})
        ok = ThetaSettings(
            q_diag=np.full(41, 1e-4), std_scale=[2.0] * 41, r_diag=np.array([1.0, 4.0])
        )
        assert ok.q_diag == [1e-4] * 41 and ok.r_diag == [1.0, 4.0]

    def test_unknown_key_and_bad_values(self):
        with pytest.raises(SettingsValidationError, match="sigma"):
            ThetaSettings.from_document({"sigma": 1.0})
        with pytest.raises(SettingsValidationError, match="r_scale"):
            ThetaSettings.from_document({"r_scale": 0.0})
        with pytest.raises(SettingsValidationError, match="std_scale"):
            ThetaSettings.from_document({"std_scale": [0.0] * 41})

    def test_q_scale_blocks(self):
        with pytest.raises(ValueError, match="unknown block"):
            ThetaSettings(q_scale={"nope": 2.0})
        assert (
            ThetaSettings(q_scale={name: 2.0 for name in BLOCK_INDICES}).q_scale[
                "methanogenesis"
            ]
            == 2.0
        )
        grouped = ThetaSettings(q_groups={"a": [0, 1], "b": [6]}, q_scale={"a": 0.5})
        assert grouped.to_theta() == {
            "q_groups": {"a": [0, 1], "b": [6]},
            "q_scale": {"a": 0.5},
        }
        with pytest.raises(ValueError, match="indices"):
            ThetaSettings(q_groups={"a": [41]})

    def test_to_theta_is_the_tuners_dict(self):
        assert ThetaSettings().to_theta() == {}
        raw = {"p0_scale": 0.3, "r_scale": 1.4, "sigma_hi": 10.0, "gamma": 1.3}
        assert ThetaSettings.from_document(raw).to_theta() == raw

    @pytest.mark.parametrize(
        "path", REFERENCE_FILES, ids=[p.stem for p in REFERENCE_FILES]
    )
    def test_load_theta_reads_the_packaged_references(self, path):
        theta = load_theta(path)
        raw = json.loads(path.read_text(encoding="utf-8"))["theta"]
        assert theta.to_theta() == raw
        assert len(theta.q_diag) == 41 and len(theta.std_scale) == 41

    def test_reference_theta_goes_through_load_theta(self):
        theta, interval = reference_theta("full")
        assert (
            theta
            == json.loads(
                (REFERENCE_DIR / "cmaes_full_winner.json").read_text(encoding="utf-8")
            )["theta"]
        )
        assert interval is None

    def test_load_theta_accepts_a_bare_theta(self, tmp_path):
        path = tmp_path / "theta.json"
        path.write_text(json.dumps({"r_scale": 2.0}), encoding="utf-8")
        assert load_theta(path).r_scale == 2.0
        path.write_text(
            json.dumps({"theta": {"r_scale": 2.0, "bogus": 1}}), encoding="utf-8"
        )
        with pytest.raises(SettingsValidationError, match="bogus"):
            load_theta(path)

    def test_apply_theta_validates_its_input(self):
        with pytest.raises(SettingsValidationError, match="bogus"):
            fr._apply_theta(None, None, {"bogus": 1.0})
        with pytest.raises(SettingsValidationError, match="q_diag"):
            fr.theta_settings({"q_diag": [1.0]})
        assert fr.theta_settings(None) == ThetaSettings()
        settings = ThetaSettings(r_scale=2.0)
        assert fr.theta_settings(settings) is settings


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------
class TestUkfSettings:
    def test_variant(self):
        for variant in fr.VARIANT_STATES:
            UkfSettings(variant=variant)
        with pytest.raises(SettingsValidationError, match="unknown variant"):
            EstimationSettings.from_document({"ukf": {"variant": "ekf"}})

    def test_sensors(self):
        assert available_sensors() == sorted(DEFAULT_SENSOR_NOISE_STD)
        assert UkfSettings(sensor_noise={"Q_gas": 20.0}).sensor_noise == {"q_gas": 20.0}
        with pytest.raises(ValueError, match="unknown sensor"):
            UkfSettings(sensor_noise={"radar": 1.0})
        with pytest.raises(ValueError, match="positive"):
            UkfSettings(sensor_noise={"ph": -0.1})

    def test_ranges(self):
        with pytest.raises(ValueError):
            UkfSettings(fostac_every_days=-1.0)
        with pytest.raises(ValueError):
            UkfSettings(alpha=0.0)
        with pytest.raises(ValueError):
            UkfSettings(gamma_override=0.0)

    def test_defaults_match_the_estimator(self):
        defaults = {f.name: f.default for f in dataclasses.fields(UkfEstimator)}
        for name in (
            "variant",
            "prune",
            "alpha",
            "beta",
            "kappa",
            "gamma_override",
            "process_noise_scale",
        ):
            assert getattr(UkfSettings(), name) == defaults[name]
        assert (
            UkfSettings().initial_uncertainty_relative
            == defaults["initial_uncertainty_relative"]
        )
        assert UkfSettings().theta is None and defaults["theta"] is None


class TestPinnSettings:
    @pytest.fixture(autouse=True)
    def _torch(self):
        pytest.importorskip("torch")

    def test_arch_is_parsed_and_canonical(self):
        assert PinnSettings().arch == "d4_w128_tanh_ff4"
        assert PinnSettings(arch="ff4_silu_d4").arch == "d4_w128_silu_ff4"
        with pytest.raises(ValueError, match="architecture"):
            PinnSettings(arch="d4_w128_relu")

    def test_bridge_follows_the_lags(self):
        assert PinnSettings(bridge="lag3").bridge == "lag3"
        with pytest.raises(ValueError, match="bridge"):
            PinnSettings(bridge="lag2")
        assert PinnSettings(bridge="lag2", roll={"lags_days": [2.0]}).bridge == "lag2"
        with pytest.raises(ValueError, match="distinct"):
            PinnSettings(roll={"lags_days": [1.0, 1.0]})

    def test_defaults_match_the_study(self):
        from pyadm1ode_estimation.estimation.pinn.rolling import RollingConfig
        from pyadm1ode_estimation.estimation.pinn.train import TrainConfig

        roll, cfg, settings = (
            RollingConfig(window_days=10.0),
            TrainConfig(),
            PinnSettings(),
        )
        for name in type(settings.roll).model_fields:
            expected = getattr(roll, name)
            expected = list(expected) if isinstance(expected, tuple) else expected
            assert getattr(settings.roll, name) == expected
        for name in type(settings.train).model_fields:
            assert getattr(settings.train, name) == getattr(cfg, name)


class TestObserverParts:
    def test_train_settings_mirror_the_train_signature(self):
        parameters = inspect.signature(ObserverEstimator.train).parameters
        assert set(ObserverTrainSettings.model_fields) == set(parameters) - {"data"}
        for name, field in ObserverTrainSettings.model_fields.items():
            assert field.default == parameters[name].default
        with pytest.raises(SettingsValidationError, match="momentum"):
            EstimationSettings.from_document({"observer": {"train": {"momentum": 0.9}}})

    def test_online_settings_mirror_the_driver_signature(self):
        pytest.importorskip("torch")
        from pyadm1ode_estimation.estimation.observer.online import (
            SlidingWindowObserver,
        )

        parameters = inspect.signature(SlidingWindowObserver.__init__).parameters
        for name, field in OnlineObserverSettings.model_fields.items():
            assert field.default == parameters[name].default
        with pytest.raises(ValueError, match="min_steps"):
            OnlineObserverSettings(window_hours=12, dt_hours=1.0, min_steps=13)
        with pytest.raises(ValueError):
            OnlineObserverSettings(finetune_every=-1)


def test_estimator_names_match_the_registry():
    assert set(available_estimators()) == set(ESTIMATOR_NAMES)
    for name in ESTIMATOR_NAMES:
        EstimationSettings(estimator=name)
    with pytest.raises(SettingsValidationError, match="estimator"):
        EstimationSettings.from_document({"estimator": "kalman"})


# ---------------------------------------------------------------------------
# Reading, applying, building
# ---------------------------------------------------------------------------
@needs_meta
class TestUkfReadApply:
    def test_read_reports_the_running_filter(self, ukf):
        settings = read_settings(ukf)
        assert settings.estimator == "ukf" and settings.ukf.variant == "full"
        assert (
            settings.ukf.theta.to_theta() == ukf.theta
        )  # the loaded reference, not None
        assert settings.ukf.sensor_noise == {} and settings.ukf.alpha == 1.0
        assert EstimationSettings.from_document(settings.to_document()) == settings

    def test_apply_rebuilds_the_runner(self, ukf):
        changed = EstimationSettings.from_document(
            {
                "ukf": {
                    "variant": "adcore",
                    "theta": {"r_scale": 1.5, "q_diag": [1e-4] * 41},
                    "alpha": 0.5,
                    "sensor_noise": {"q_gas": 20.0},
                    "initial_uncertainty_relative": 0.1,
                    "fostac_every_days": 7.0,
                }
            }
        )
        apply_settings(ukf, changed)
        assert (
            ukf.variant == "adcore"
            and ukf.runner.variant == "adcore"
            and ukf.runner.core is not None
        )
        assert ukf.theta == {"r_scale": 1.5, "q_diag": [1e-4] * 41}
        assert ukf.runner.filter_options() == {
            "alpha": 0.5,
            "sensor_noise": {"q_gas": 20.0},
            "initial_uncertainty_relative": 0.1,
        }
        assert ukf.runner.fostac_every_days == 7.0
        assert read_settings(ukf) == changed

    def test_theta_none_loads_the_reference_of_the_variant(self, ukf):
        apply_settings(ukf, EstimationSettings(ukf=UkfSettings(variant="adcore")))
        assert (
            ukf.theta == reference_theta("adcore")[0]
            and ukf.theta != reference_theta("full")[0]
        )

    def test_wrong_kind_is_rejected(self, ukf):
        with pytest.raises(ValueError, match="build_estimator_from_settings"):
            apply_settings(ukf, EstimationSettings(estimator="pinn"))
        with pytest.raises(TypeError):
            read_settings(object())

    def test_build_from_settings(self, dataset):
        settings = EstimationSettings(
            ukf=UkfSettings(
                variant="adcore", prune=False, theta=ThetaSettings(r_scale=2.0)
            )
        )
        est = build_estimator_from_settings(settings, dataset)
        assert (
            isinstance(est, UkfEstimator)
            and est.theta == {"r_scale": 2.0}
            and not est.runner.prune
        )
        assert read_settings(est) == settings
        reference = build_estimator_from_settings(EstimationSettings(), dataset)
        assert reference.theta == UkfEstimator(dataset).theta

    def test_runner_passes_the_filter_options_to_build_ukf(self, dataset, monkeypatch):
        """Cut the runner off at ``build_ukf``: the plant is built, the filter is not."""
        captured: dict = {}

        class Captured(Exception):
            pass

        def fake_build_ukf(*args, **kwargs):
            captured.update(kwargs)
            raise Captured

        monkeypatch.setattr(fr, "build_ukf", fake_build_ukf)
        runner = fr.make_ukf_runner(
            dataset.meta,
            alpha=0.5,
            kappa=1.0,
            sensor_noise={"q_gas": 20.0},
            initial_uncertainty_relative=0.1,
        )
        n_sub, steps = len(dataset.meta["substrates"]), 3
        episode = SimpleNamespace(
            obs={
                "measurements": np.ones((steps, len(dataset.meta["sensors"]))),
                "feed_noisy": np.ones((steps, n_sub)),
                "time": np.arange(steps) / 24.0,
                "x0": np.full(41, 0.1),  # replaces the warm-up
            }
        )
        with pytest.raises(Captured):
            runner({"p0_scale": 2.0, "process_noise_scale": 3.0}, episode)
        assert (
            captured["alpha"] == 0.5
            and captured["kappa"] == 1.0
            and captured["beta"] == 2.0
        )
        assert captured["sensor_noise"] == {"q_gas": 20.0}
        assert captured["initial_uncertainty_relative"] == pytest.approx(0.2)
        assert (
            captured["process_noise_scale"] == 3.0
            and captured["gamma_override"] is None
        )

    def test_default_options_keep_the_cache_key(self, dataset):
        default = fr.make_ukf_runner(dataset.meta)
        assert default.filter_options() == {}
        assert (
            default.cache_key()
            == fr.make_ukf_runner(dataset.meta, alpha=1.0, sensor_noise={}).cache_key()
        )
        assert (
            default.cache_key()
            != fr.make_ukf_runner(dataset.meta, alpha=0.5).cache_key()
        )


class TestPinnReadApply:
    @pytest.fixture
    def pinn(self):
        """A PinnEstimator with the study defaults, without loading the training split."""
        pytest.importorskip("torch")
        from pyadm1ode_estimation.estimation.pinn.model import ArchConfig
        from pyadm1ode_estimation.estimation.pinn.rolling import RollingConfig
        from pyadm1ode_estimation.estimation.pinn.train import TrainConfig

        est = object.__new__(PinnEstimator)
        est.dataset, est.name, est.split, est.verbose = None, "pinn", "test", False
        est.arch, est.cfg, est.roll, est.bridge = (
            ArchConfig(fourier_features=4),
            TrainConfig(),
            RollingConfig(),
            "hold",
        )
        return est

    def test_round_trip(self, pinn):
        settings = read_settings(pinn)
        assert settings.estimator == "pinn" and settings.pinn.arch == "d4_w128_tanh_ff4"
        assert (
            settings.pinn.roll.window_days == 20.0
        )  # read what the object has, not the study default
        changed = EstimationSettings.from_document(
            {
                "estimator": "pinn",
                "pinn": {
                    "arch": "d3_w64_silu_ff2_ln",
                    "bridge": "lag1",
                    "roll": {
                        "window_days": 10.0,
                        "steps_warm": 100,
                        "lags_days": [1.0],
                    },
                    "train": {"steps": 500, "lambda_phys": 0.5},
                },
            }
        )
        apply_settings(pinn, changed)
        assert pinn.arch.depth == 3 and pinn.arch.layer_norm and pinn.bridge == "lag1"
        assert (
            pinn.roll.window_days == 10.0
            and pinn.roll.steps_warm == 100
            and pinn.roll.lags_days == (1.0,)
        )
        assert (
            pinn.cfg.steps == 500
            and pinn.cfg.lambda_phys == 0.5
            and pinn.cfg.data_source == "states"
        )
        assert read_settings(pinn) == changed


@pytest.mark.skipif(
    not DEFAULT_OBSERVER_CHECKPOINT.exists(), reason="observer checkpoint not present"
)
class TestObserverReadApply:
    def test_read_and_apply(self):
        pytest.importorskip("torch")
        est = ObserverEstimator.load(DEFAULT_OBSERVER_CHECKPOINT)
        settings = read_settings(est)
        assert (
            settings.estimator == "observer"
            and settings.observer.checkpoint == DEFAULT_OBSERVER_CHECKPOINT
        )
        assert settings.observer.train.epochs == est.recipe["epochs"]
        net = est.net
        apply_settings(est, settings)  # same checkpoint: nothing reloaded
        assert est.net is net
        est.checkpoint = None  # as if trained in this process
        apply_settings(est, settings)
        assert est.net is not net and est.checkpoint == DEFAULT_OBSERVER_CHECKPOINT
        built = build_estimator_from_settings(
            EstimationSettings(estimator="observer"), None
        )
        assert (
            isinstance(built, ObserverEstimator)
            and built.checkpoint == DEFAULT_OBSERVER_CHECKPOINT
        )


# ---------------------------------------------------------------------------
# Service and binding
# ---------------------------------------------------------------------------
@needs_meta
class TestService:
    def test_apply_diff_rollback(self, ukf, tmp_path):
        store = JsonlSettingsStore(tmp_path / "history.jsonl", EstimationSettings)
        service = SettingsService(store, initial=read_settings(ukf))
        version = service.apply(
            {"ukf": {"alpha": 0.5, "sensor_noise": {"q_gas": 20.0}}},
            author="t",
            reason="test",
        )
        assert version.version == 2 and version.settings.ukf.alpha == 0.5
        assert [str(c) for c in service.diff(1, 2)] == [
            "ukf.alpha: 1.0 -> 0.5",
            "ukf.sensor_noise.q_gas: None -> 20.0",
        ]
        with pytest.raises(SettingsValidationError, match="unknown sensor"):
            service.apply(
                {"ukf": {"sensor_noise": {"radar": 1.0}}}, author="t", reason="typo"
            )
        back = service.rollback(1, author="t", reason="undo")
        assert (
            back.version == 3
            and back.kind == "rollback"
            and back.settings == service.get(1).settings
        )
        assert (
            len(
                JsonlSettingsStore(
                    tmp_path / "history.jsonl", EstimationSettings
                ).versions()
            )
            == 3
        )

    def test_variant_change_resets_the_theta(self, ukf):
        service = SettingsService(
            InMemorySettingsStore(EstimationSettings), initial=read_settings(ukf)
        )
        assert service.settings.ukf.theta is not None
        assert service.validate({"ukf": {"variant": "adcore"}}).ukf.theta is None
        kept = service.validate(
            {"ukf": {"variant": "adcore", "theta": {"r_scale": 2.0}}}
        ).ukf.theta
        assert kept.r_scale == 2.0
        assert (
            service.validate({"ukf": {"variant": "full", "alpha": 0.5}}).ukf.theta
            is not None
        )  # same variant

    def test_bound_estimator_syncs_before_running(self, ukf, monkeypatch):
        service = SettingsService(
            InMemorySettingsStore(EstimationSettings), initial=read_settings(ukf)
        )
        bound = BoundEstimator(ukf, service)
        calls: list = []
        monkeypatch.setattr(
            ukf, "run", lambda *args, **kwargs: calls.append(args) or "traj"
        )
        assert bound.run("series") == "traj" and bound.applied_version == 1
        service.apply({"ukf": {"variant": "adcore"}}, author="t", reason="core")
        assert (
            bound.sync() == 2
            and ukf.variant == "adcore"
            and ukf.runner.core is not None
        )
        assert bound.run("series") == "traj" and bound.versions_used == [1, 2]
        assert bound.variant == "adcore"  # attribute access passes through


class TestDescribe:
    def test_describe_estimator(self):
        for name in available_estimators():
            described = describe_estimator(name)
            assert described["name"] == name and described["description"]
            assert described["parameters"]["additionalProperties"] is False
        assert "variant" in describe_estimator("ukf")["parameters"]["properties"]
        assert (
            "epochs"
            in describe_estimator("observer")["parameters"]["$defs"][
                "ObserverTrainSettings"
            ]["properties"]
        )
        with pytest.raises(KeyError):
            describe_estimator("kalman")

    def test_root_schema_has_every_part(self):
        assert set(EstimationSettings.describe()["properties"]) == {
            "estimator",
            "ukf",
            "pinn",
            "observer",
            "online_observer",
        }
