# Fortune

面向美股的量化研究 / 回测 / 参数优化 / 模拟盘框架。纯 Python + Numba + Polars，所有参数集中在 YAML 中，
可通过命令行覆盖任意字段，并可放进搜索空间做优化。

```
数据层 ──► 策略 (目标权重 / 打分) ──► 组合构建 ──► 执行与成本模型 ──► 指标 / 报告
  │                                                     ▲
  └── 多频率对齐 (无未来函数)            同一套策略代码 ──┴──► 模拟盘 (逐 bar 滚动) ──► Broker (Sim / Alpaca)
```

## 功能概览

| 模块 | 内容 |
|---|---|
| 数据 | 合成数据（因子结构、上市/退市、协整对、与日线一致的分钟线）、本地 CSV、Parquet 分区存储、yfinance、Alpaca；稠密 `(时间 × 标的)` 数组 + `.npy` 内存映射缓存 |
| 多频率 | `data.freq` 为引擎主频率，`data.extra_freqs` 加载其他频率；`DataBundle.align()` 只取**已完成**的 bar，杜绝未来函数 |
| 股票池 | 价格、成交额、上市天数、流动性前 N 名过滤；`universe.membership_file` 支持按日期的历史成分（消除幸存者偏差） |
| 策略 | `ma_cross` 均线交叉 · `donchian` 通道突破 + ATR 止损 · `rsi_reversion` RSI 均值回归 · `multi_factor` 多因子 · `pairs` 配对套利（指定或滚动自动选对）· `ml_signal` 机器学习（清洗 + 隔离期的滚动训练）· `daily_select_intraday` 日线选股 + 日内择时 |
| 因子库 | momentum / vol_adj_momentum / residual_momentum / reversal / volatility / low_volatility / rsi / ma_ratio / price_to_high / zscore_price / volume_trend / dollar_volume / atr_pct / market_beta |
| 组合 | top_k / quantile / rank / zscore / passthrough；多空 gross/net；等权 / 打分 / 逆波动率加权；单票上限；组合波动率目标；按 N 根 bar 或 日/周/月/季 调仓；权重 EMA 平滑 |
| 执行 | 下一根 bar 开盘或收盘成交、延迟、bps 和每股佣金及最低佣金、固定滑点、平方根冲击成本、成交量参与率上限、调仓阈值、整手、是否允许做空、融券费、现金和保证金利息、退市强平 |
| 引擎 | `shares`：精确的股数-现金记账（Numba）；`weights`：权重-收益近似（大规模扫描用） |
| 优化 | 网格 / 随机 / Optuna（TPE、CMA-ES、NSGA-II、QMC，支持多目标）、约束、邻域稳健选参、多进程（fork 共享数据）、Walk-forward |
| 过拟合检验 | Deflated Sharpe Ratio（Bailey & López de Prado 2014）、PBO / CSCV（Bailey 等 2015）、参数稳定性热力图、Walk-forward 效率 |
| 模拟盘 | `LiveRunner` 每根 bar 调用与回测**同一份**策略和组合代码；`SimBroker` 与回测成本模型一致（测试保证回放结果与回测逐 bar 相同）；`AlpacaBroker` / `AlpacaPollingFeed` 已预留（见下方“未验证部分”） |

## 安装

```bash
python -m venv .venv
```

```bash
. .venv/bin/activate
```

```bash
pip install -e ".[all,dev]"
```

## 快速开始

```bash
fortune strategies                      # 列出全部策略及参数默认值
```

```bash
fortune config -c configs/ma_cross.yaml # 打印完整配置（含所有默认值）
```

```bash
fortune backtest -c configs/ma_cross.yaml strategy.params.fast=10 execution.slippage_bps=5
```

```bash
fortune optimize -c configs/ma_cross.yaml optimize.n_jobs=4
```

```bash
fortune walkforward -c configs/ma_cross.yaml
```

```bash
fortune factor -c configs/multi_factor.yaml --horizons 1,5,21
```

```bash
fortune paper -c configs/ma_cross.yaml paper.replay_start=2023-06-01
```

结果写入 `runs/<名称>/`，包括 `report.html`（净值、回撤、敞口、参数热力图）、`metrics.json`、`equity.csv`、`trades.parquet`、`trials.csv` 等。

`configs/` 下的示例默认使用合成数据，可以离线直接运行。注意：合成数据中注入了动量效应，示例跑出的收益只用于验证流程，**不代表任何真实策略表现**。

## 配置

- 每个示例都以 `base: base.yaml` 继承公共参数；`base` 支持多级和多个文件。
- 所有模型 `extra="forbid"`，拼错字段会直接报错。
- 命令行 `a.b.c=value` 可覆盖任意字段（值按 YAML 解析，日期保持为字符串）；列表元素用下标，例如 `strategy.params.factors.0.weight=0.5`。
- 搜索空间写法：

```yaml
optimize:
  method: optuna            # grid | random | optuna
  objective: [sharpe, max_drawdown]
  direction: [maximize, minimize]
  constraints: {max_drawdown: {max: 0.3}}
  select: neighborhood      # 选“邻域平均最优”而非单点最优
  space:
    strategy.params.fast: {type: int, low: 5, high: 50, step: 5}
    strategy.params.factors.1.weight: {type: float, low: 0, high: 1.5}
    portfolio.rebalance: {type: categorical, choices: ["W", "M", "21"]}
    execution.rebalance_threshold: {type: float, low: 0, high: 0.01}
```

`strategy / portfolio / execution / universe / backtest` 下的字段都可以调；`data` 等节在一次运行内固定。

## 自定义策略

```python
import numpy as np
from pydantic import Field
from fortune.strategy import Strategy, StrategyParams, register
from fortune.features.library import sma

class MyParams(StrategyParams):
    window: int = Field(50, ge=2)

@register("my_strategy")
class MyStrategy(Strategy):
    Params = MyParams
    output = "weights"          # 或 "score"：交给组合层做 top_k / quantile 等

    def warmup(self) -> int:
        return self.p.window

    def generate(self, data):   # 返回 (T, N)；第 t 行只能使用 t 收盘及之前的信息
        c = np.asarray(data.primary.close)
        return (c > sma(c, self.p.window)).astype(float) / data.primary.N
```

配置中写 `strategy.name: my_strategy`（或 `package.module:MyStrategy`）。建议在 `tests/test_lookahead.py` 的用例表里加一行，自动检测未来函数。

## 时间约定（防未来函数）

- `Panel.index` 存的是 bar **完成**的时间（UTC 纳秒）。日线为纽约时间 16:00，分钟线为 bar 结束时间。
- 第 `t` 行信号在 `t + execution.delay` 行成交（默认下一根开盘）。`delay=0` 且 `price=close` 时会给出警告。
- 每个策略和组合层都有扰动测试：修改 `t0` 之后的数据，`t0` 及之前的输出必须完全不变。

## 性能（本仓库开发容器实测，4 核）

| 规模 | 操作 | 耗时 |
|---|---|---|
| 500 只 × 2520 日 | 单次回测（JIT 已缓存） | ~0.1 s |
| 500 只 × 2520 日 | 网格 200 组参数，4 进程 | 6.8 s |
| 500 只 × 2520 日 | Optuna 150 trials，4 进程 | 9.4 s |
| 5000 只 × 5040 日 | 单次多因子 / 均线回测 | 1.4–1.8 s |
| 5000 只 × 5040 日 | 随机搜索 32 组，4 进程 | 34.7 s，峰值内存约 4 GB |

性能相关的设计：Numba 内核（`nogil`，按列或按行并行）；特征按参数做进程内缓存，调参时跨 trial 复用；数据用 mmap 缓存；用 fork 进程池共享数据，worker 内的 Numba 线程数按 核数/进程数 分配。
Numba 默认改用 fork 安全的 `workqueue` 线程层（GNU OpenMP 层在 fork 后会直接中止进程），可通过环境变量 `NUMBA_THREADING_LAYER` 覆盖。

## 数据来源与注意事项

- **yfinance**：日线可用；分钟线历史很短（1m 最近约 30 天，每次请求最多 7 天；2m～90m 约 60 天；1h 约 730 天）；基本不包含已退市股票。
- **Alpaca**：免费账户可查询早于 15 分钟的 SIP 历史数据，分钟线回测主要依赖它。需要设置环境变量 `ALPACA_API_KEY_ID` / `ALPACA_API_SECRET_KEY`。
- **幸存者偏差**：没有配置 `universe.membership_file` 时，框架会发出警告。用免费数据源做全市场选股，回测收益会被系统性高估。拿到带退市股的历史成分数据后，只需提供 `symbol,start,end` 格式的 CSV。
- 推荐方案：日线覆盖全市场，分钟线只拉选中的子集（`data.extra_symbols`）。

## 验证状态（请先看这里）

- **yfinance**：已在开发环境联网实测。下载 15 只股票的日线（2012 年至今）后入库、回测；入库数据的价格和时间戳（含夏令时切换）已与 yfinance 原始数据逐条核对。盘中尚未完成的当日 bar 会被丢弃，不会被当作收盘价写入。
- **Alpaca**：请求参数、返回字段、交易接口字段都已对照 Alpaca 官方 OpenAPI 文档（Market Data v1.1、Trading API v2.0.1）核对，并用模拟 HTTP 会话测试了翻页、时间戳换算、空头持仓方向、零股限制、跨零订单拆分、dry-run 和实盘双重开关。**尚未用真实 API key 跑过。** 首次使用请先设 `paper.dry_run: true`。
  - 一处假设：文档没有写明分钟线 `t` 是区间开始还是结束，代码按“开始”处理（完成时间 = `t` + bar 长度）。拿到 key 后请先用一根已知的 bar 核对。日线不受影响（三种常见写法都能映射到正确的交易日）。
- 实盘下单需要同时满足 `paper.allow_live: true` 和环境变量 `FORTUNE_ALLOW_LIVE=1`，否则一律走模拟盘端点。
- 模拟盘按滚动窗口（`paper.lookback_bars`）计算信号。对有状态的策略（如通道突破），如果窗口比回测历史短，信号可能与回测不同。

## 测试

```bash
python -m pytest -q
```

覆盖内容：各内核与 pandas 参考实现对拍；Alpaca 适配器（模拟 HTTP 会话）；每个策略和组合层的未来函数扰动检测；引擎记账（成本、做空、整手、参与率、退市）；模拟盘回放与回测逐 bar 一致；网格、随机、Optuna 并行调参；PBO 与 DSR 在纯噪声和真实信号上的表现；Walk-forward；存储往返；跨夏令时的日历计算。

## 目录

```
src/fortune/
  config/      Pydantic schema、YAML 继承、命令行覆盖
  data/        Panel、Parquet 存储、mmap 缓存、数据源、日历、股票池、多频率 DataBundle
  features/    Numba 内核、特征缓存、因子库
  strategy/    基类与注册表；library/ 下为内置策略
  portfolio/   打分转权重、杠杆、波动率目标、调仓日历
  engine/      Numba 模拟内核与 Backtester
  optimize/    搜索、Walk-forward、DSR / PBO
  analytics/   指标、因子 IC、HTML 报告
  execution/   Broker 抽象、SimBroker、Alpaca
  live/        LiveRunner、回放 / 轮询数据源
  ml/          Ridge、清洗后的滚动切分
configs/       示例配置
tests/
```
