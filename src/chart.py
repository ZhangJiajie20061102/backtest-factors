"""零依赖图表输出。

环境里装不上 matplotlib，索性手写 SVG：不引入依赖、体积几十 KB、
GitHub 的 README 能直接渲染，还能用浏览器放大不糊。
上图净值曲线（策略 vs 基准），下图回撤面积。
"""
from __future__ import annotations

import pathlib

import pandas as pd

W, H = 960, 520
PAD_L, PAD_R, PAD_T = 62, 22, 46
TOP_BOTTOM, DD_TOP, DD_BOTTOM = 330, 382, 470


def _scale(v: float, lo: float, hi: float, y0: float, y1: float) -> float:
    """把数值映射到纵向像素坐标（SVG 的 y 轴向下，所以要反过来）。"""
    if hi == lo:
        return (y0 + y1) / 2
    return y1 - (v - lo) / (hi - lo) * (y1 - y0)


def _polyline(xs: list[float], ys: list[float]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def equity_svg(nav: pd.Series, nav_bench: pd.Series, title: str) -> str:
    idx = nav.index
    n = len(idx)
    if n < 2:
        raise ValueError("数据点太少，画不出曲线")

    x0, x1 = PAD_L, W - PAD_R
    xs = [x0 + i / (n - 1) * (x1 - x0) for i in range(n)]

    lo = min(float(nav.min()), float(nav_bench.min()))
    hi = max(float(nav.max()), float(nav_bench.max()))
    span = max(hi - lo, 1e-6)
    lo, hi = lo - span * 0.06, hi + span * 0.06

    y_nav = [_scale(float(v), lo, hi, PAD_T, TOP_BOTTOM) for v in nav]
    y_bench = [_scale(float(v), lo, hi, PAD_T, TOP_BOTTOM) for v in nav_bench]

    # 回撤
    dd = nav / nav.cummax() - 1
    dd_lo = float(dd.min())
    dd_lo = dd_lo * 1.12 if dd_lo < 0 else -0.01
    y_dd = [_scale(float(v), dd_lo, 0.0, DD_TOP, DD_BOTTOM) for v in dd]
    dd_area = f"M {xs[0]:.1f},{_scale(0.0, dd_lo, 0.0, DD_TOP, DD_BOTTOM):.1f} " + \
              _polyline(xs, y_dd).replace(" ", " L ") + \
              f" L {xs[-1]:.1f},{_scale(0.0, dd_lo, 0.0, DD_TOP, DD_BOTTOM):.1f} Z"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="-apple-system,Segoe UI,Microsoft YaHei,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{PAD_L}" y="26" font-size="15" font-weight="600" fill="#1f2933">{title}</text>',
        # 策略图例
        f'<line x1="{W - 200}" y1="21" x2="{W - 176}" y2="21" stroke="#d94f3d" stroke-width="2.4"/>',
        f'<text x="{W - 170}" y="26" font-size="12" fill="#52606d">策略</text>',
        f'<line x1="{W - 118}" y1="21" x2="{W - 94}" y2="21" stroke="#8a94a6" stroke-width="2.4" stroke-dasharray="5 4"/>',
        f'<text x="{W - 88}" y="26" font-size="12" fill="#52606d">等权基准</text>',
    ]

    # 横向网格 + 纵轴刻度
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        y = _scale(v, lo, hi, PAD_T, TOP_BOTTOM)
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e4e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" font-size="11" fill="#7b8794" text-anchor="end">{v:.2f}</text>')

    # 纵向年份网格
    years = sorted({d.year for d in idx})
    for yr in years:
        pos = next((i for i, d in enumerate(idx) if d.year == yr), None)
        if pos is None:
            continue
        x = xs[pos]
        parts.append(f'<line x1="{x:.1f}" y1="{PAD_T}" x2="{x:.1f}" y2="{DD_BOTTOM}" stroke="#eef1f4" stroke-width="1"/>')
        if yr != years[0]:
            parts.append(f'<text x="{x:.1f}" y="{DD_BOTTOM + 20}" font-size="11" fill="#7b8794" text-anchor="middle">{yr}</text>')

    # 曲线
    parts.append(f'<polyline points="{_polyline(xs, y_bench)}" fill="none" stroke="#8a94a6" stroke-width="1.8" stroke-dasharray="5 4"/>')
    parts.append(f'<polyline points="{_polyline(xs, y_nav)}" fill="none" stroke="#d94f3d" stroke-width="2.2"/>')

    # 回撤区
    parts.append(f'<text x="{PAD_L}" y="{DD_TOP - 12}" font-size="12" fill="#52606d">回撤</text>')
    parts.append(f'<line x1="{x0}" y1="{_scale(0.0, dd_lo, 0.0, DD_TOP, DD_BOTTOM):.1f}" x2="{x1}" '
                 f'y2="{_scale(0.0, dd_lo, 0.0, DD_TOP, DD_BOTTOM):.1f}" stroke="#cbd2d9" stroke-width="1"/>')
    parts.append(f'<path d="{dd_area}" fill="#d94f3d" fill-opacity="0.16"/>')
    parts.append(f'<polyline points="{_polyline(xs, y_dd)}" fill="none" stroke="#d94f3d" stroke-width="1.4"/>')
    parts.append(f'<text x="{x0 - 8}" y="{_scale(0.0, dd_lo, 0.0, DD_TOP, DD_BOTTOM) + 4:.1f}" font-size="11" '
                 f'fill="#7b8794" text-anchor="end">0%</text>')
    parts.append(f'<text x="{x0 - 8}" y="{DD_BOTTOM + 4}" font-size="11" fill="#7b8794" text-anchor="end">{dd_lo * 100:.0f}%</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def write(nav: pd.Series, nav_bench: pd.Series, path: pathlib.Path, title: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(equity_svg(nav, nav_bench, title), encoding="utf-8")
    return path
