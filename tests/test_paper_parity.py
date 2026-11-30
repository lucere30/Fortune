"""Paper-trading replay (SimBroker + LiveRunner) must reproduce the vectorised backtest."""
import numpy as np
import pytest

from fortune.config import config_with
from fortune.live.runner import LiveRunner, ReplayFeed
from fortune.execution import SimBroker


@pytest.mark.parametrize("strategy,port", [
    ({"name": "ma_cross", "params": {"fast": 10, "slow": 40, "sizing": "inverse_vol"}}, {"rebalance": "1"}),
    ({"name": "multi_factor", "params": {}}, {"scheme": "top_k", "long_k": 5, "short_k": 5, "long_only": False,
                                             "rebalance": "W"}),
])
def test_replay_matches_backtest(bt, small_cfg, tmp_path, strategy, port):
    cfg = config_with(small_cfg, {"strategy": strategy, **{f"portfolio.{k}": v for k, v in port.items()},
                                  "execution.slippage_bps": 3.0, "execution.commission_per_share": 0.005,
                                  "execution.min_commission": 1.0, "execution.rebalance_threshold": 0.001,
                                  "paper.lookback_bars": 10_000, "paper.state_dir": str(tmp_path)})
    res = bt.run(cfg)
    feed = ReplayFeed(bt.data, 0, bt.data.primary.T)
    broker = SimBroker(cfg.backtest.init_cash, cfg.execution, 252.0)
    runner = LiveRunner(cfg, feed, broker)
    runner.warmup = 1
    eq = np.array([e for _, e in runner.run()])
    runner.close()
    np.testing.assert_allclose(eq, res.equity, rtol=1e-9)
