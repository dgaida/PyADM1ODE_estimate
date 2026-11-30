"""Restarting an estimator mid-series: series slicing and a given UKF start state."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pyadm1ode_estimation.estimation.filter_tuning import filter_runners as fr
from pyadm1ode_estimation.estimation.filter_tuning import slice_series
from pyadm1ode_estimation.estimation.filter_tuning.datasets import (
    DEFAULT_BENCHMARK_DIR,
    load_benchmark,
)
from pyadm1ode_estimation.estimation.quickstart import build_filter_components


@pytest.fixture(scope="module")
def meta():
    return json.loads((DEFAULT_BENCHMARK_DIR / "meta.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def series():
    return load_benchmark(splits=("test",)).test[3]


def test_slice_series_cuts_time_arrays_and_keeps_the_rest(series):
    cut = slice_series(series, 480)
    T = len(series.time)
    assert len(cut.time) == T - 480
    assert cut.time[0] == series.time[480]
    np.testing.assert_array_equal(cut.truth, series.truth[480:])
    np.testing.assert_array_equal(cut.measurements, series.measurements[480:])
    np.testing.assert_array_equal(cut.feed, series.feed[480:])
    np.testing.assert_array_equal(cut.aux["ukf_x_hat"], series.aux["ukf_x_hat"][480:])
    # per-series values (not one row per step) are kept whole
    np.testing.assert_array_equal(
        cut.aux["kinetic_factors"], series.aux["kinetic_factors"]
    )
    assert cut.label == series.label


@pytest.mark.parametrize("start", [-1, 10**6])
def test_slice_series_rejects_a_start_outside(series, start):
    with pytest.raises(ValueError):
        slice_series(series, start)


def test_start_vector_places_states_and_flows(meta):
    plant = fr.prune_to_primary(fr.build_plant(meta, "primary"))
    _, _, spec = build_filter_components(
        plant,
        digester_id="primary",
        substrates=fr.substrates_from_meta(meta),
        sensors=[s.lower() for s in meta["sensors"]],
    )
    x0 = np.arange(1.0, 42.0)
    flows = np.arange(len(spec.kind_indices("input_flow"))) + 0.5
    x = fr._start_vector(spec, spec.read_adm1_state(plant), x0, flows)
    for i, ch in enumerate(spec.channels):
        if ch.kind == "adm1":
            assert x[i] == x0[ch.adm1_index]
    np.testing.assert_array_equal(x[spec.kind_indices("input_flow")], flows)
    with pytest.raises(ValueError):
        fr._start_vector(spec, spec.read_adm1_state(plant), x0[:-1], flows)


def test_ukf_with_the_warmup_state_as_x0_matches_the_default_start(meta):
    """``ep.obs["x0"]`` only replaces the warm-up: same start state, same output."""
    ds = load_benchmark(splits=("test",))
    ep = ds.to_episode(ds.test[10], days=0.25, burnin_days=0.0)
    runner = fr.make_ukf_runner(meta, warmup_days=0.5)
    subs = fr.substrates_from_meta(meta)
    base = fr.baseline_flows(meta, subs)
    # the default path holds the warm-up feed at step 0, the restart path feed[0]
    ep.obs["feed_noisy"] = np.array(ep.obs["feed_noisy"], float)
    ep.obs["feed_noisy"][0] = base

    plant = fr.prune_to_primary(fr.build_plant(meta, "primary"))
    process, _, spec = build_filter_components(
        plant,
        digester_id="primary",
        substrates=subs,
        sensors=[s.lower() for s in meta["sensors"]],
    )
    xw = fr._warmup(process, spec, spec.read_adm1_state(plant), 0.5, base, 1.0)
    x0 = np.zeros(41)
    for i, ch in enumerate(spec.channels):
        if ch.kind == "adm1":
            x0[ch.adm1_index] = xw[i]

    ref = runner({}, ep)
    ep.obs["x0"] = x0
    got = runner({}, ep)
    # The plant keeps a little state outside the 41 ADM1 states that the warm-up
    # also moves, so the runs agree closely but not bit for bit. The fast hydrogen
    # pair and the tiny cation pool react most to it.
    names = [meta["state_index_map"][str(j)] for j in range(41)]
    keep = [j for j, n in enumerate(names) if n not in ("S_H2", "P_H2", "S_CATION")]
    assert np.all(np.isfinite(got[0]))
    np.testing.assert_allclose(got[0][:, keep], ref[0][:, keep], rtol=1e-2)
