"""绩效指标。

所有输入都是「日频收益率序列」（小数，不是百分比）。
年化按 252 个交易日折算；无风险利率默认 2%，与一年期国债大致对齐，
这个假设会在 README 里写明——面试被问到时必须能说出为什么取这个数。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252
RISK_FREE = 0.02


def total_return(ret: pd.Series) -> float:
    return float((1 + ret).prod() - 1)


def annual_return(ret: pd.Series) -> float:
    n = len(ret)
    if n == 0:
        return 0.0
    return float((1 + ret).prod() ** (TRADING_DAYS / n) - 1)


def annual_volatility(ret: pd.Series) -> float:
    if len(ret) < 2:
        return 0.0
    return float(ret.std(ddof=1) * math.sqrt(TRADING_DAYS))


def sharpe(ret: pd.Series, risk_free: float = RISK_FREE) -> float:
    """夏普 = (年化收益 - 无风险利率) / 年化波动。分母为 0 时返回 0，不返回 inf。"""
    vol = annual_volatility(ret)
    if vol == 0:
        return 0.0
    return (annual_return(ret) - risk_free) / vol


def max_drawdown(ret: pd.Series) -> float:
    """最大回撤：净值从历史高点回落的最大幅度，返回负数。"""
    if len(ret) == 0:
        return 0.0
    nav = (1 + ret).cumprod()
    peak = nav.cummax()
    return float((nav / peak - 1).min())


def calmar(ret: pd.Series) -> float:
    mdd = abs(max_drawdown(ret))
    if mdd == 0:
        return 0.0
    return annual_return(ret) / mdd


def win_rate(ret: pd.Series, freq: str = "ME") -> float:
    """按周期（默认月）统计盈利周期占比。"""
    if len(ret) == 0:
        return 0.0
    monthly = (1 + ret).resample(freq).prod() - 1
    if len(monthly) == 0:
        return 0.0
    return float((monthly > 0).sum() / len(monthly))


def summary(ret: pd.Series, benchmark: pd.Series | None = None) -> dict:
    """把常用指标打成一张表。传入基准时额外给出超额收益与信息比。"""
    out = {
        "累计收益": total_return(ret),
        "年化收益": annual_return(ret),
        "年化波动": annual_volatility(ret),
        "夏普比率": sharpe(ret),
        "最大回撤": max_drawdown(ret),
        "卡玛比率": calmar(ret),
        "月度胜率": win_rate(ret),
        "交易日数": len(ret),
    }
    if benchmark is not None and len(benchmark) > 0:
        excess = ret.loc[ret.index.intersection(benchmark.index)] - benchmark.loc[ret.index.intersection(benchmark.index)]
        out["基准年化"] = annual_return(benchmark)
        out["基准累计"] = total_return(benchmark)
        out["超额年化"] = annual_return(ret) - annual_return(benchmark)
        tracking = excess.std(ddof=1) * math.sqrt(TRADING_DAYS)
        out["信息比率"] = float(excess.mean() * TRADING_DAYS / tracking) if tracking else 0.0
    return out
