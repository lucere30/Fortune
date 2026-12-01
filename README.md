# Fortune

面向**美股和 A 股**的量化研究 / 回测 / 参数优化 / 模拟盘框架。纯 Python + Numba + Polars；
所有参数既可以在**浏览器中文界面**里点选，也可以写在 YAML 里用命令行运行；Windows 用户可直接下载 exe。

```
数据层 ──► 策略 (目标权重 / 打分) ──► 组合构建 ──► 执行与成本模型（美股 / A股规则）──► 指标 / 报告
  │                                                     ▲
  └── 多频率对齐 (无未来函数)            同一套策略代码 ──┴──► 模拟盘 (逐根K线) ──► Broker (本地模拟 / Alpaca)
```

## Windows 一键使用（推荐）

1. 下载最新版（无需登录，链接固定）：<https://github.com/lucere30/Fortune/releases/latest/download/Fortune-windows.zip>
   ——历史版本见 [Releases 页面](https://github.com/lucere30/Fortune/releases)。每次 `claude/windows-ui` 分支有更新，且 Linux / Windows 全部测试和 exe 自检通过后，会自动发布新版本（保留最近 5 个）。
2. 解压到任意**可写**文件夹（如“文档”或 D 盘），不要放在 `C:\Program Files`。
3. 双击 `Fortune\Fortune.exe`：会弹出一个黑色窗口（运行日志），并自动在浏览器打开中文界面。关闭黑窗口或在网页里点「退出程序」即可结束。
4. Windows 可能提示“已保护你的电脑”（程序未做数字签名）：点「更多信息」→「仍要运行」。

配置、下载的数据、缓存和报告都保存在 `Fortune.exe` 所在文件夹（`configs/`、`data/`、`cache/`、`runs/`），整个文件夹可以直接拷贝到别的电脑。
首次运行某类计算时会编译 Numba 内核，需要多等十几秒到几十秒，之后会从缓存读取。

## 浏览器中文界面

命令行用户运行：

```bash
fortune ui
```

| 页面 | 功能 |
|---|---|
| 策略回测 | 选市场（美股 / A股）、数据源、策略；参数表单按策略定义自动生成；一键回测，显示核心指标、净值、回撤、仓位、期末持仓、最近成交，并可打开完整 HTML 报告 |
| 参数优化 | 勾选要调的参数并填写范围 → 网格 / 随机 / Optuna；进度条可停止；显示最优参数、Deflated Sharpe、PBO、参数稳定性热力图、排名表；“应用”按钮一键带回回测 |
| 滚动验证 | Walk-forward：训练窗口内寻优 + 下一段样本外检验，显示拼接的样本外净值和各折结果 |
| 因子分析 | 打分型策略的 IC、ICIR、t 值、分层收益 |
| 模拟盘 | 启动 / 停止；历史回放（可设置节奏逐根观看）或实时行情；实时显示权益曲线、持仓、订单和成交；Alpaca 密钥可在页面输入（只保存在本次运行的内存里） |
| 数据下载 | yfinance / Alpaca / akshare / baostock 下载到本地，并显示本地已有数据 |
| 任务记录 | 本次运行的所有任务及结果 |

顶部可载入预设配置、导入 / 导出 YAML、把当前配置保存到 `configs/user/`。界面只监听本机 `127.0.0.1`，接口需要页面内嵌的随机令牌，其他网站无法调用。

## A 股支持

在配置里设置 `data.market: cn`（界面里选「市场 = A股」）后，自动启用以下规则：

| 规则 | 实现 |
|---|---|
| T+1 | 当天买入的股份当天不能卖出（日线和分钟线都生效） |
| 涨跌停 | 成交价位于涨停价时不能买、位于跌停价时不能卖；涨跌停价 = 除权参考价 × (1 ± 幅度)，四舍五入到 0.01 元 |
| 涨跌幅 | 主板 10%；创业板 2020-08-24 起 20%（之前 10%）；科创板 20%；北交所 30%；主板 ST 5%，2026-07-06 起 10% |
| 新股 | 科创板、创业板（2020-08-24 起）、主板（2023-04-10 起）上市前 5 个交易日不设涨跌幅；更早的主板 / 创业板新股首日 +44% / −36%；北交所首日不设限 |
| 停牌 | 停牌（或成交量为 0）当天不能交易 |
| 印花税 | 卖出单边：2023-08-28 前 0.1%，之后 0.05% |
| 过户费 | 双向：2022-04-29 前 0.002%，之后 0.001% |
| 整手 | 买入 100 股整数倍；零股只能一次性全部卖出 |
| 做空 | 不允许（融券未建模） |
| 佣金 | 默认万 2.5、最低 5 元（各券商不同，请改成你的费率） |
| 时段 | 北京时间 9:30–11:30、13:00–15:00；年化按约 242 个交易日（可用 `backtest.bars_per_year` 覆盖） |

数据源：

- **akshare**（默认）：腾讯行情的不复权日线 + 新浪的后复权因子（新浪不可用时按分红送转记录自行计算，两种方法结果一致）。腾讯自带的“后复权”价格经核验不是纯等比复权（会压低日收益），因此没有使用。没有历史 ST 标记。
- **baostock**：提供交易所前收盘价、ST 标记、停牌状态；开发环境网络无法连接它，代码按其文档编写，**未实测**。
- `fortune data cn-symbols --out data/cn` 生成全 A 股代码表（含沪深退市股及上市、退市日期）和历史成分文件，可用于消除幸存者偏差。

```bash
fortune data fetch -c configs/cn_akshare_daily.yaml
```

```bash
fortune backtest -c configs/cn_akshare_daily.yaml
```

A 股模拟盘只支持本地模拟撮合（`paper.broker: sim`），实时行情可用 `paper.feed: akshare`。

## 从源码安装

```bash
python -m venv .venv
```

```bash
. .venv/bin/activate
```

（Windows 下为 `.venv\Scripts\activate`）

```bash
pip install -e ".[all,dev]"
```

## 命令行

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

## 功能概览

| 模块 | 内容 |
|---|---|
| 数据 | 合成数据（美股 / A股风格）、本地 CSV、Parquet 分区存储、yfinance、Alpaca、akshare、baostock；稠密 `(时间 × 标的)` 数组 + `.npy` 内存映射缓存 |
| 多频率 | `data.freq` 为引擎主频率，`data.extra_freqs` 加载其他频率；`DataBundle.align()` 只取**已完成**的 bar，杜绝未来函数 |
| 股票池 | 价格、成交额、上市天数、流动性前 N 名、剔除 ST；`universe.membership_file` 支持按日期的历史成分（消除幸存者偏差） |
| 策略 | `ma_cross` 均线交叉 · `donchian` 通道突破 + ATR 止损 · `rsi_reversion` RSI 均值回归 · `multi_factor` 多因子 · `pairs` 配对套利（指定或滚动自动选对）· `ml_signal` 机器学习（清洗 + 隔离期的滚动训练）· `daily_select_intraday` 日线选股 + 日内择时 |
| 因子库 | momentum / vol_adj_momentum / residual_momentum / reversal / volatility / low_volatility / rsi / ma_ratio / price_to_high / zscore_price / volume_trend / dollar_volume / atr_pct / market_beta |
| 组合 | top_k / quantile / rank / zscore / passthrough；多空 gross/net；等权 / 打分 / 逆波动率加权；单票上限；组合波动率目标；按 N 根 bar 或 日/周/月/季 调仓；权重 EMA 平滑 |
| 执行 | 下一根 bar 开盘或收盘成交、延迟、bps 和每股佣金及最低佣金、固定滑点、平方根冲击成本、成交量参与率上限、调仓阈值、整手、是否允许做空、融券费、现金和保证金利息、退市强平；A 股规则见上 |
| 引擎 | `shares`：精确的股数-现金记账（Numba）；`weights`：权重-收益近似（大规模扫描用，不含整手 / 涨跌停 / T+1） |
| 优化 | 网格 / 随机 / Optuna（TPE、CMA-ES、NSGA-II、QMC，支持多目标）、约束、邻域稳健选参、多进程、Walk-forward、可中途停止 |
| 过拟合检验 | Deflated Sharpe Ratio（Bailey & López de Prado 2014）、PBO / CSCV（Bailey 等 2015）、参数稳定性热力图、Walk-forward 效率 |
| 模拟盘 | `LiveRunner` 每根 bar 调用与回测**同一份**策略和组合代码；`SimBroker` 与回测成本和 A 股规则一致（测试保证回放与回测逐 bar 相同）；`AlpacaBroker`（美股模拟盘 / 实盘） |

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

性能相关的设计：Numba 内核（`nogil`，按列或按行并行）；特征按参数做进程内缓存，调参时跨 trial 复用；数据用 mmap 缓存；worker 内的 Numba 线程数按 核数/进程数 分配。

多进程方式：Linux 用 fork（子进程直接继承已加载的数据）；Windows / macOS 用 spawn，子进程以内存映射方式读取父进程写出的 `.npy` 数据，不经过序列化复制，结果与 fork 完全一致（有测试保证）。spawn 模式下每个子进程启动时要多花约 1–4 秒（导入、映射数据、读取已编译内核），整个调参任务只发生一次；全市场规模时每个子进程各自缓存因子，内存比 Linux 高。可用环境变量 `FORTUNE_MP_START=fork|spawn` 强制指定。
Linux 下 Numba 默认改用 fork 安全的 `workqueue` 线程层（GNU OpenMP 层在 fork 后会直接中止进程），可通过环境变量 `NUMBA_THREADING_LAYER` 覆盖。

## 数据来源与注意事项

- **yfinance**：日线可用；分钟线历史很短（1m 最近约 30 天，每次请求最多 7 天；2m～90m 约 60 天；1h 约 730 天）；基本不包含已退市股票。
- **Alpaca**：免费账户可查询早于 15 分钟的 SIP 历史数据，分钟线回测主要依赖它。需要设置环境变量 `ALPACA_API_KEY_ID` / `ALPACA_API_SECRET_KEY`（Windows：`setx ALPACA_API_KEY_ID 你的KeyID`，重新打开程序生效），或在界面「模拟盘」页输入。
- **akshare**：免费、无需注册，但它抓取的是网站接口：接口名称会随版本改名（代码已做兼容），东方财富接口在请求频繁时会限流，下载全市场日线需要较长时间（实测约 5 秒 / 只）。
- **幸存者偏差**：没有配置 `universe.membership_file` 时，框架会发出警告。用免费数据源做全市场选股，回测收益会被系统性高估。拿到带退市股的历史成分数据后，只需提供 `symbol,start,end` 格式的 CSV。
- 推荐方案：日线覆盖全市场，分钟线只拉选中的子集（`data.extra_symbols`）。

## 验证状态（请先看这里）

- **yfinance**：已联网实测。15 只股票 2012 年至今的日线入库后，价格和时间戳（含夏令时切换）与原始数据逐条一致；盘中尚未完成的当日 bar 会被丢弃。
- **Alpaca**：已用真实（模拟盘）密钥实测：
  - 2024 年 SPY / AAPL 日线 504 根与 yfinance 时间戳全部对齐，收盘价最大差异 0.0055%；
  - 分钟线 `t` 是 bar **开始**时间（09:30 那根 5 分钟线包含开盘集合竞价成交量，开盘价等于日线开盘价），代码据此换算；
  - 读取模拟盘账户、按策略生成订单（dry-run，未真正发送）均正常。**真正提交订单还没有实测过**，首次使用请先保持 `paper.dry_run: true`。
- **A 股 akshare**：已联网实测 15 只股票 2016 年至今的日线；除息日参考价经核对（如平安银行 2024-06-14：10.80 − 0.719 = 10.08）。东方财富分钟线接口在开发环境被限流，**未实测**。
- **baostock**：开发环境无法连接，**未实测**。
- **Windows exe**：由 GitHub Actions 在 Windows 机器上运行全部测试、打包并对 exe 做自检（回测、多进程调参、界面服务），全部通过才会发布 Release。双击后自动打开浏览器这一步无法在 CI 中观察。
- 实盘下单需要同时满足 `paper.allow_live: true` 和环境变量 `FORTUNE_ALLOW_LIVE=1`，否则一律走模拟盘端点。
- 模拟盘按滚动窗口（`paper.lookback_bars`）计算信号。对有状态的策略（如通道突破），如果窗口比回测历史短，信号可能与回测不同。

## 测试

```bash
python -m pytest -q
```

覆盖内容：各内核与 pandas 参考实现对拍；A 股规则（板块、涨跌幅日期表、新股、印花税 / 过户费、T+1、整手、复权与除权参考价、A 股模拟盘与回测一致）；网页服务（访问控制、任务往返、路径安全）；spawn 与 fork 调参结果一致；Alpaca 适配器（模拟 HTTP 会话）；每个策略和组合层的未来函数扰动检测；引擎记账（成本、做空、整手、参与率、退市）；模拟盘回放与回测逐 bar 一致；网格、随机、Optuna 并行调参；PBO 与 DSR 在纯噪声和真实信号上的表现；Walk-forward；存储往返；跨夏令时的日历计算。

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
  market/      市场定义（时区、交易时段）与 A 股规则
  execution/   Broker 抽象、SimBroker、Alpaca
  live/        LiveRunner、回放 / 轮询数据源
  ml/          Ridge、清洗后的滚动切分
  ui/          网页服务与中文前端（static/index.html）
configs/       示例配置
packaging/     exe 启动器与 PyInstaller 配置
.github/workflows/  测试 + Windows exe 打包 + 自动发布 Release
tests/
```
