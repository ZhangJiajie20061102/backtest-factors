"""回测入口。

    python run.py                                  # 默认：动量 20 日，2021-01 至今
    python run.py --factor reversal_5 --top 8      # 换因子、换持仓数
    python run.py --refresh                        # 强制重新抓数据

产出：
    output/equity.svg      净值 + 回撤图（README 顶部直接引用）
    output/report.md       本次运行的完整结果，含参数与指标
    output/factor_compare.md  五个因子在同一区间、同一规则下的横向对比
"""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from src import chart, data, engine, factors, metrics, universe  # noqa: E402

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "output"


def build_close(rows_by_code: dict[str, list[dict]]) -> pd.DataFrame:
    """把 {代码: 日线列表} 拼成收盘价矩阵。停牌日按前值填充，避免 NaN 传染因子。"""
    frames = {}
    for code, rows in rows_by_code.items():
        if not rows:
            continue
        s = pd.Series(
            {pd.Timestamp(r["date"]): r["close"] for r in rows},
            name=code,
            dtype="float64",
        )
        frames[code] = s
    close = pd.DataFrame(frames).sort_index()
    # 只在上市之后才有值：先按前值填充，再丢掉全程无数据的列
    close = close.ffill()
    return close.dropna(axis=1, how="all")


def fmt_pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description="横截面因子回测")
    today = dt.date.today().isoformat()
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=today)
    ap.add_argument("--factor", default="momentum_20", choices=list(factors.REGISTRY))
    ap.add_argument("--top", type=int, default=10, help="每期持仓只数")
    ap.add_argument("--cost", type=float, default=0.001, help="单边交易成本，0.001=千分之一")
    ap.add_argument("--refresh", action="store_true", help="忽略缓存重新抓数据")
    args = ap.parse_args()

    print(f"\n== 区间 {args.start} ~ {args.end} ｜ 标的 {len(universe.CODES)} 只 ｜ "
          f"因子 {args.factor} ｜ 持仓 {args.top} 只 ｜ 单边成本 {args.cost:.3%}")
    print("-- 拉取行情")
    rows = data.load_universe(universe.CODES, args.start, args.end, refresh=args.refresh)

    close = build_close(rows)
    if close.empty:
        print("没有拿到任何数据，退出")
        return 1
    print(f"-- 有效标的 {close.shape[1]} 只，交易日 {close.shape[0]} 个 "
          f"（{close.index[0].date()} ~ {close.index[-1].date()}）")

    fac = factors.get(args.factor, close)
    result = engine.run(close, fac, top_n=args.top, cost_rate=args.cost)
    stats = metrics.summary(result["ret"], result["benchmark_ret"])

    # ---- 控制台输出 ----
    print("\n-- 结果")
    width = max(len(k) for k in stats) + 2
    for k, v in stats.items():
        shown = f"{v:.4f}" if isinstance(v, float) and abs(v) < 10 else (
            f"{v:.2%}" if isinstance(v, float) else str(v))
        if k in ("累计收益", "年化收益", "年化波动", "最大回撤", "月度胜率", "基准年化", "基准累计", "超额年化"):
            shown = fmt_pct(v)
        elif k in ("夏普比率", "卡玛比率", "信息比率"):
            shown = f"{v:.2f}"
        print(f"  {k:<{width}}{shown}")
    print(f"  {'年均换手':<{width}}{result['turnover_annual']:.2%}")
    print(f"  {'成本拖累(累计)':<{width}}{result['cost_drag']:.2%}")
    print(f"  {'调仓次数':<{width}}{len(result['rebalance_dates'])}")

    print(f"\n-- 最新一期持仓（{result['last_rebalance'].date()}）")
    print("  " + "、".join(f"{c} {universe.name_of(c)}" for c in result["holdings_last"]))

    # ---- 分年度收益 ----
    yr = result["ret"].index.year
    yearly = pd.DataFrame(
        {
            "策略": (1 + result["ret"]).groupby(yr).prod() - 1,
            "基准": (1 + result["benchmark_ret"]).groupby(yr).prod() - 1,
        }
    )
    yearly["超额"] = yearly["策略"] - yearly["基准"]
    print("\n-- 分年度收益")
    for y, row in yearly.iterrows():
        print(f"  {y}  策略 {row['策略']:>8.2%}   基准 {row['基准']:>8.2%}   超额 {row['超额']:>+8.2%}")

    # ---- 成本敏感性 ----
    sweep_rows = []
    for c in (0.0, 0.0005, 0.001, 0.002, 0.003):
        r = engine.run(close, fac, top_n=args.top, cost_rate=c)
        s = metrics.summary(r["ret"], result["benchmark_ret"])
        sweep_rows.append({"成本": c, "年化": s["年化收益"], "夏普": s["夏普比率"],
                           "最大回撤": s["最大回撤"]})
    print("\n-- 成本敏感性（单边费率）")
    for row in sweep_rows:
        print(f"  {row['成本']:.2%}  年化 {row['年化']:>7.2%}   夏普 {row['夏普']:>5.2f}   "
              f"回撤 {row['最大回撤']:>7.2%}")

    # ---- 图表 ----
    OUT.mkdir(parents=True, exist_ok=True)
    svg = chart.write(
        result["nav"],
        result["nav_benchmark"],
        OUT / "equity.svg",
        f"{args.factor} · 月频调仓 · 持仓 {args.top} 只 · {close.index[0].date()} ~ {close.index[-1].date()}",
    )
    print(f"\n-- 图已生成：{svg.relative_to(ROOT)}")

    # ---- 报告 ----
    lines = [
        "# 回测结果",
        "",
        f"- 区间：{close.index[0].date()} ~ {close.index[-1].date()}（{close.shape[0]} 个交易日）",
        f"- 标的池：{close.shape[1]} 只（见 `src/universe.py`）",
        f"- 因子：`{args.factor}` ｜ 持仓 {args.top} 只 ｜ 月频调仓 ｜ 单边成本 {args.cost:.3%}",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
    ]
    for k, v in stats.items():
        if k in ("累计收益", "年化收益", "年化波动", "最大回撤", "月度胜率", "基准年化", "基准累计", "超额年化"):
            lines.append(f"| {k} | {fmt_pct(v)} |")
        elif k in ("夏普比率", "卡玛比率", "信息比率"):
            lines.append(f"| {k} | {v:.2f} |")
        else:
            lines.append(f"| {k} | {v} |")
    lines += [
        f"| 年均换手 | {result['turnover_annual']:.2%} |",
        f"| 成本拖累 | {result['cost_drag']:.2%} |",
        f"| 调仓次数 | {len(result['rebalance_dates'])} |",
        "",
        "## 分年度收益",
        "",
        "| 年份 | 策略 | 基准 | 超额 |",
        "| --- | --- | --- | --- |",
    ]
    for y, row in yearly.iterrows():
        lines.append(f"| {y} | {row['策略']:.2%} | {row['基准']:.2%} | {row['超额']:+.2%} |")
    lines += [
        "",
        "## 成本敏感性",
        "",
        "同一个因子，只改单边费率。这一节回答的是「如果成本比我假设的高，结论还成立吗」。",
        "",
        "| 单边费率 | 年化收益 | 夏普 | 最大回撤 |",
        "| --- | --- | --- | --- |",
    ]
    for row in sweep_rows:
        lines.append(f"| {row['成本']:.2%} | {row['年化']:.2%} | {row['夏普']:.2f} | {row['最大回撤']:.2%} |")
    lines += [
        "",
        "![净值与回撤](equity.svg)",
        "",
        f"最新一期持仓（{result['last_rebalance'].date()}）："
        + "、".join(f"{universe.name_of(c)}" for c in result["holdings_last"]),
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # ---- 多因子横向对比 ----
    print("-- 五个因子横向对比（同规则）")
    rows_cmp = []
    for fname in factors.REGISTRY:
        f_df = factors.get(fname, close)
        try:
            r = engine.run(close, f_df, top_n=args.top, cost_rate=args.cost)
        except RuntimeError:
            continue
        s = metrics.summary(r["ret"], r["benchmark_ret"])
        rows_cmp.append(
            {
                "因子": fname,
                "年化收益": s["年化收益"],
                "夏普": s["夏普比率"],
                "最大回撤": s["最大回撤"],
                "超额年化": s.get("超额年化", 0.0),
            }
        )
        print(f"  {fname:<14}{s['年化收益']:>9.2%}{s['夏普比率']:>9.2f}{s['最大回撤']:>9.2%}")

    cmp_lines = [
        "# 因子横向对比",
        "",
        f"同区间（{close.index[0].date()} ~ {close.index[-1].date()}）、同持仓数（{args.top}）、"
        f"同成本（{args.cost:.3%}）、月频调仓。",
        "",
        "| 因子 | 年化收益 | 夏普 | 最大回撤 | 超额年化 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows_cmp:
        cmp_lines.append(
            f"| `{r['因子']}` | {r['年化收益']:.2%} | {r['夏普']:.2f} | "
            f"{r['最大回撤']:.2%} | {r['超额年化']:+.2%} |"
        )
    cmp_lines.append("")
    (OUT / "factor_compare.md").write_text("\n".join(cmp_lines), encoding="utf-8")
    print(f"\n-- 报告：{(OUT / 'report.md').relative_to(ROOT)}、"
          f"{(OUT / 'factor_compare.md').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
