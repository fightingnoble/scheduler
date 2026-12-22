"""Tests for utils.load_pickle legacy module-path remapping and error handling."""

import pickle

import pytest

from modeling.hardware.legacy.resource_agent import Resource_model_int
from offline.sched.scheduling_table import SchedulingTableInt
from utils import load_pickle


def test_load_pickle_reads_normal_pickle(tmp_path):
    p = tmp_path / "normal.pkl"
    payload = {"a": [1, 2, 3], "b": "ok"}
    p.write_bytes(pickle.dumps(payload))
    assert load_pickle(p) == payload


def test_load_pickle_remaps_legacy_module_paths(tmp_path):
    # Use protocol=0 (newline-delimited GLOBAL opcodes) so module names can be rewritten cleanly.
    raw = pickle.dumps(Resource_model_int(size=2), protocol=0)
    for old_mod in (b"model.resource_agent", b"modeling.hardware.resource_agent"):
        legacy_raw = raw.replace(b"modeling.hardware.legacy.resource_agent", old_mod)
        assert old_mod in legacy_raw
        p = tmp_path / f"legacy_res_{old_mod.decode()}.pkl"
        p.write_bytes(legacy_raw)
        loaded = load_pickle(p)
        assert isinstance(loaded, Resource_model_int)
        assert loaded.size == 2

    raw_tab = pickle.dumps(SchedulingTableInt(num_resources=2, num_time_slots=1, id=0, name="t"), protocol=0)
    legacy_tab = (
        raw_tab
        .replace(b"offline.sched.scheduling_table", b"sched.scheduling_table")
        .replace(b"modeling.hardware.legacy.resource_agent", b"model.resource_agent")
    )
    p_tab = tmp_path / "legacy_tab.pkl"
    p_tab.write_bytes(legacy_tab)
    loaded_tab = load_pickle(p_tab)
    assert isinstance(loaded_tab, SchedulingTableInt)
    assert loaded_tab.num_resources == 2


def test_load_pickle_missing_file_raises_file_not_found(tmp_path):
    missing = tmp_path / "does_not_exist.pkl"
    with pytest.raises(FileNotFoundError):
        load_pickle(missing)


def test_load_pickle_corrupted_file_raises_unpickling_error(tmp_path):
    bad = tmp_path / "corrupt.pkl"
    bad.write_bytes(b"not a valid pickle stream")
    with pytest.raises(pickle.UnpicklingError):
        load_pickle(bad)
