"""指标计算测试：用能手算的序列验证，不依赖任何真实数据。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src import metrics


def series(values: list[float]) -> pd.Series:
    idx = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.Series(values, index=idx)


def test_total_return_compounds() -> None:
    ret = series([0.1, 0.1])
    assert abs(metrics.total_return(ret) - 0.21) < 1e-12


def test_max_drawdown_simple_case() -> None:
    # 净值 1 → 1.10 → 0.88，回撤 20%
    ret = series([0.10, -0.20])
    assert abs(metrics.max_drawdown(ret) - (-0.20)) < 1e-12


def test_max_drawdown_monotonic_up_is_zero() -> None:
    ret = series([0.01] * 10)
    assert metrics.max_drawdown(ret) == 0.0


def test_zero_volatility_does_not_explode() -> None:
    # 全程不涨不跌：波动为 0，夏普应返回 0 而不是 inf 或 nan
    ret = series([0.0] * 30)
    assert metrics.annual_volatility(ret) == 0.0
    assert metrics.sharpe(ret) == 0.0


def test_annual_return_matches_compounding() -> None:
    daily = 0.001
    ret = series([daily] * 252)
    expected = (1 + daily) ** 252 - 1
    assert abs(metrics.annual_return(ret) - expected) < 1e-9


def test_annual_volatility_scales_by_sqrt_252() -> None:
    rng = np.random.default_rng(42)
    ret = series(list(rng.normal(0, 0.01, 500)))
    assert abs(metrics.annual_volatility(ret) - ret.std(ddof=1) * math.sqrt(252)) < 1e-12


def test_win_rate_counts_positive_months() -> None:
    # 两个月度周期：一个月赚，一个月亏
    idx = pd.to_datetime(["2024-01-10", "2024-01-20", "2024-02-10", "2024-02-20"])
    ret = pd.Series([0.02, 0.01, -0.03, -0.01], index=idx)
    assert abs(metrics.win_rate(ret) - 0.5) < 1e-12


def test_summary_keys_present() -> None:
    ret = series([0.001, -0.002, 0.003] * 20)
    s = metrics.summary(ret)
    for key in ("累计收益", "年化收益", "年化波动", "夏普比率", "最大回撤", "卡玛比率"):
        assert key in s
