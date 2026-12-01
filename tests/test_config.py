import pytest
from pydantic import ValidationError

from fortune.config import config_with, load_config, parse_overrides


def test_inheritance_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("execution: {slippage_bps: 7}\nstrategy: {name: ma_cross}\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\nstrategy: {params: {fast: 5, slow: 30}}\n")
    cfg = load_config(tmp_path / "child.yaml", ["execution.commission_bps=1.5", "strategy.params.fast=7"])
    assert cfg.execution.slippage_bps == 7
    assert cfg.execution.commission_bps == 1.5
    assert cfg.strategy.params == {"fast": 7, "slow": 30}


def test_typo_is_rejected():
    with pytest.raises(ValidationError):
        load_config(tree={"strategy": {"name": "x"}, "execution": {"slipage_bps": 1}})


def test_list_index_paths():
    cfg = load_config(tree={"strategy": {"name": "multi_factor", "params": {"factors": [
        {"name": "momentum", "params": {"lookback": 100}}, {"name": "reversal"}]}}})
    c2 = config_with(cfg, {"strategy.params.factors.0.params.lookback": 50, "strategy.params.factors.1.weight": 0.2})
    assert c2.strategy.params["factors"][0]["params"]["lookback"] == 50
    assert c2.strategy.params["factors"][1]["weight"] == 0.2
    assert c2.strategy.params["factors"][1]["name"] == "reversal"


def test_untunable_space_rejected():
    with pytest.raises(ValidationError):
        load_config(tree={"strategy": {"name": "x"}, "optimize": {"space": {"data.freq": {"type": "categorical",
                                                                                          "choices": ["1d"]}}}})


def test_parse_overrides():
    assert parse_overrides(["a.b=3", "c=[1, 2]", "d=null", "e=W"]) == {"a.b": 3, "c": [1, 2], "d": None, "e": "W"}


def test_example_configs_validate():
    import glob
    for f in glob.glob("configs/*.yaml"):
        if f.endswith("base.yaml"):
            continue
        load_config(f)


def test_dates_stay_strings(tmp_path):
    (tmp_path / "c.yaml").write_text("strategy: {name: ma_cross}\ndata: {start: 2020-01-02}\n")
    cfg = load_config(tmp_path / "c.yaml", ["backtest.start=2021-03-04"])
    assert cfg.data.start == "2020-01-02" and cfg.backtest.start == "2021-03-04"


def test_cn_presets_use_a_share_fees():
    import glob
    for f in glob.glob("configs/*.yaml"):
        cfg = load_config(f) if not f.endswith("base.yaml") else None
        if cfg is None or cfg.data.market != "cn":
            continue
        ex = cfg.execution
        assert ex.commission_per_share == 0 and ex.min_commission >= 5, f
        assert ex.lot_size == 100 and not ex.allow_short and not ex.fractional, f
