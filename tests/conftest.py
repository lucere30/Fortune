import numpy as np
import pytest

import fortune  # noqa: F401  (sets the fork-safe numba threading layer)
from fortune.config import load_config


@pytest.fixture(scope="session")
def small_cfg(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    return load_config(tree={
        "data": {"source": "synthetic", "cache_dir": str(cache),
                 "synthetic": {"n_assets": 60, "n_bars": 700, "momentum_strength": 0.3, "cointegrated_pairs": 4,
                               "seed": 3}},
        "strategy": {"name": "ma_cross", "params": {"fast": 10, "slow": 40}},
        "execution": {"slippage_bps": 0, "commission_bps": 0},
        "report": {"out_dir": str(tmp_path_factory.mktemp("runs"))},
    })


@pytest.fixture(scope="session")
def bt(small_cfg):
    from fortune.engine import Backtester
    return Backtester(small_cfg)


def rng():
    return np.random.default_rng(0)
