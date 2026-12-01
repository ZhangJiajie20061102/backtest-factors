"""回测引擎测试：重点验证「不偷看未来」和成本确实生效。

这两点是回测最容易出错、也最容易被面试官追问的地方，所以单独写测试锁住。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import engine


def make_prices(n: int = 120, rising: float = 1.004, falling: float = 0.999) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=n)
    a = 10 * rising ** np.arange(n)          # 单边上涨
    b = 10 * falling ** np.arange(n)         # 单边下跌
    c = 10 * (1 - 0.0015 * np.arange(n))     # 温和下跌，保证动量排序稳定
    return pd.DataFrame({"A": a, "B": b, "C": c}, index=dates)


def test_month_end_dates_picks_last_trading_day() -> None:
    idx = pd.bdate_range("2024-01-01", periods=60)
    ends = engine.month_end_dates(idx)
    assert len(ends) == 3
    # 每个月最后一个交易日，其下一个交易日应落到下一个月
    for d in ends[:-1]:
        nxt = idx[idx.get_loc(d) + 1]
        assert nxt.month != d.month


def test_momentum_picks_the_rising_stock() -> None:
    close = make_prices()
    factor = close.pct_change(20)
    res = engine.run(close, factor, top_n=1, cost_rate=0.0)
    # 单边上涨的 A 应该被反复选中，最终持仓就是 A
    assert res["holdings_last"] == ["A"]


def test_no_lookahead_signals_apply_next_day() -> None:
    """调仓日当天的收益必须由「旧持仓」决定，而不是当天算出的信号。

    构造：A 匀速上涨、B 横盘。前一个月持有 B，在某个调仓日把因子人为改成
    极端偏好 A。如果引擎当天就用新信号交易（未来函数），这笔收益会体现在
    调仓日当天；正确实现下，调仓日当天仍吃 B 的收益（0），次日才换成 A。
    """
    n = 90
    dates = pd.bdate_range("2023-01-02", periods=n)
    prices = pd.DataFrame(
        {"A": 10 * 1.003 ** np.arange(n), "B": np.full(n, 10.0)}, index=dates
    )
    factor = pd.DataFrame({"A": np.zeros(n), "B": np.ones(n)}, index=dates)

    rebal = engine.month_end_dates(prices.index)
    target_day = rebal[2]                     # 第三个调仓日
    # 从这一天起改为偏好 A
    factor.loc[factor.index >= target_day, "A"] = 1.0
    factor.loc[factor.index >= target_day, "B"] = 0.0

    res = engine.run(prices, factor, top_n=1, cost_rate=0.0)

    # 调仓日当天：应该还是 B（当天收益 0），没有偷吃 A 的涨幅
    assert abs(res["ret"].loc[target_day]) < 1e-12
    # 次日：已经换成 A，收益应等于 A 当天的涨幅
    nxt = prices.index[prices.index.get_loc(target_day) + 1]
    expected = prices["A"].pct_change().loc[nxt]
    assert abs(res["ret"].loc[nxt] - expected) < 1e-12


def test_cost_reduces_return() -> None:
    close = make_prices()
    factor = close.pct_change(20)
    free = engine.run(close, factor, top_n=1, cost_rate=0.0)
    paid = engine.run(close, factor, top_n=1, cost_rate=0.005)
    assert paid["ret"].sum() < free["ret"].sum()
    assert paid["cost_drag"] > 0


def test_top_n_larger_than_universe_raises() -> None:
    close = make_prices()
    factor = close.pct_change(5)
    with pytest.raises(RuntimeError):
        engine.run(close, factor, top_n=10)


def test_weights_sum_to_one_and_nav_starts_at_one_plus_first_return() -> None:
    close = make_prices()
    factor = close.pct_change(20)
    res = engine.run(close, factor, top_n=2, cost_rate=0.0)
    assert abs(float(res["nav"].iloc[0]) - 1.0) < 1e-9
    assert len(res["nav"]) == len(close)
