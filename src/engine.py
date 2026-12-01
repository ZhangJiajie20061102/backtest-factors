"""横截面回测引擎。

规则（也都写在 README 里，面试时按这三条讲）：
  1. **月频调仓**：每个自然月最后一个交易日收盘后计算因子、决定下月持仓。
  2. **次日起生效**：调仓日的信号只用调仓日及之前的数据，权重从下一个交易日起生效，
     这样不会出现「用当天收盘价算出信号、又用当天收益挣钱」的未来函数。
  3. **买入持有 + 期末重置**：两次调仓之间权重随涨跌漂移，不做每日再平衡，
     避免等权再平衡带来的虚假收益。
  4. **双边成本**：每次调仓按换手率收取 cost_rate（默认单边 0.1%，含佣金与冲击）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def month_end_dates(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """取每个自然月的最后一个交易日。"""
    s = pd.Series(index, index=index)
    return list(s.groupby(index.to_period("M")).max())


def run(
    close: pd.DataFrame,
    factor: pd.DataFrame,
    top_n: int = 10,
    cost_rate: float = 0.001,
    benchmark: pd.Series | None = None,
) -> dict:
    """执行回测。

    close    收盘价矩阵（index=交易日，columns=代码）
    factor   因子值矩阵，同形状，数值越大越看多
    top_n    每期持有的股票数
    cost_rate 单边交易成本
    """
    close = close.sort_index()
    rets = close.pct_change().fillna(0.0)
    dates = close.index
    codes = list(close.columns)

    rebal = month_end_dates(dates)
    rebal_set = set(rebal)

    # 预计算每个调仓日的目标权重（信号日 t → 权重从 t+1 生效）
    targets: dict[pd.Timestamp, np.ndarray] = {}
    picks_log: dict[pd.Timestamp, list[str]] = {}
    for d in rebal:
        row = factor.loc[d].dropna()
        if len(row) < top_n:
            continue
        picked = row.nlargest(top_n).index.tolist()
        w = np.zeros(len(codes))
        idx = [codes.index(c) for c in picked]
        w[idx] = 1.0 / len(idx)
        targets[d] = w
        picks_log[d] = picked

    if not targets:
        raise RuntimeError("没有任何调仓日满足持仓数量要求，检查因子窗口是否过长")

    values = rets.to_numpy()                      # (T, N)
    weights = np.zeros(len(codes))
    port_ret = np.zeros(len(dates))
    turnover_series = np.zeros(len(dates))
    pending: np.ndarray | None = None             # 上一交易日生成的、今日生效的目标权重

    for i, d in enumerate(dates):
        # 1) 昨日信号今天生效
        if pending is not None:
            traded = np.abs(pending - weights).sum() / 2     # 单边换手率
            port_ret[i] -= traded * cost_rate * 2            # 买卖双边都收费
            turnover_series[i] = traded
            weights = pending.copy()
            pending = None

        # 2) 今日收益
        r = values[i]
        gross = float(weights @ r)
        port_ret[i] += gross

        # 3) 权重随涨跌漂移（不做每日再平衡）
        if weights.sum() > 0:
            grown = weights * (1 + r)
            total = grown.sum()
            weights = grown / total if total > 0 else weights

        # 4) 收盘后出信号，明日生效
        if d in rebal_set and d in targets:
            pending = targets[d]

    ret = pd.Series(port_ret, index=dates, name="strategy")

    # 基准：全样本等权，每日再平衡（作为「什么都不做」的对照）
    bench = benchmark
    if bench is None:
        bench = rets.mean(axis=1)
    bench = bench.reindex(dates).fillna(0.0)

    nav = (1 + ret).cumprod()
    nav_bench = (1 + bench).cumprod()

    # 年均换手：统计实际发生的单边换手率，再按年折算
    years = max(len(dates) / TRADING_DAYS, 1e-9)
    turnover_annual = float(turnover_series.sum() / years)

    return {
        "ret": ret,
        "benchmark_ret": bench,
        "nav": nav,
        "nav_benchmark": nav_bench,
        "rebalance_dates": sorted(targets),
        "holdings_last": picks_log[sorted(targets)[-1]],
        "last_rebalance": sorted(targets)[-1],
        "turnover_annual": turnover_annual,
        "cost_drag": float(turnover_series.sum() * cost_rate * 2),
        "universe_size": len(codes),
    }
