"""因子定义。

约定：所有因子接收收盘价矩阵（index=交易日，columns=股票代码），
返回同形状的因子值矩阵。**数值越大越看多**，这样回测层只需要统一取 top N，
不用为每个因子写一套方向判断。
"""
from __future__ import annotations

import pandas as pd


def momentum(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """动量：过去 N 个交易日的累计涨幅。涨得多的继续涨（趋势假设）。"""
    return close.pct_change(window)


def reversal(close: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """短期反转：取过去 N 日涨幅的负值。跌得多的反弹（均值回复假设）。"""
    return -close.pct_change(window)


def low_volatility(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """低波动：取日收益波动率的负值，波动越小因子值越高（低波异象）。"""
    ret = close.pct_change()
    return -ret.rolling(window).std()


def ma_gap(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """均线偏离：收盘价相对 N 日均线的偏离度，正得越多说明越强势。"""
    return close / close.rolling(window).mean() - 1


REGISTRY = {
    "momentum_20": lambda c: momentum(c, 20),
    "momentum_60": lambda c: momentum(c, 60),
    "reversal_5": lambda c: reversal(c, 5),
    "low_vol_20": lambda c: low_volatility(c, 20),
    "ma_gap_20": lambda c: ma_gap(c, 20),
}


def get(name: str, close: pd.DataFrame) -> pd.DataFrame:
    if name not in REGISTRY:
        raise KeyError(f"未知因子 {name}，可选：{', '.join(REGISTRY)}")
    return REGISTRY[name](close)
