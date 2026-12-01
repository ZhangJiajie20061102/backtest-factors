"""行情数据获取与本地缓存。

两个数据源，主备切换：
  1. 东方财富（一次请求能给全区间，首选）
  2. 腾讯行情（单次上限 640 根 K 线，需要按时间倒着翻页）

只用标准库 urllib，不引入 requests / akshare —— 少一个依赖，跑起来少一个坑。
抓下来的结果按「一只票一个 CSV」落在 data/cache，重复运行不会重复请求。
"""
from __future__ import annotations

import csv
import json
import pathlib
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Connection": "close"}
CACHE = pathlib.Path(__file__).resolve().parent.parent / "data" / "cache"

EM_API = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
TX_API = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
TX_PAGE = 640               # 腾讯单次返回上限
REQUEST_GAP = 0.35          # 相邻请求最小间隔（秒），太快会被服务端直接断连接

COLUMNS = ["date", "open", "close", "high", "low", "volume", "amount"]
_last_call = [False]


# ---------------------------------------------------------------- 工具
def _http_json(url: str, timeout: int = 20, retries: int = 3) -> dict:
    """带重试的 GET。两个数据源在短时间内被连续请求时都会偶尔返回 501 或断连，
    这类错误几乎都是一次性的，退避重试比换源有效。"""
    last = None
    for attempt in range(retries):
        if attempt:
            time.sleep(REQUEST_GAP * (2 ** attempt))
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:                       # noqa: BLE001
            last = exc
    raise RuntimeError(f"请求失败（重试 {retries} 次）：{last}")


def _throttle() -> None:
    if _last_call[0]:
        time.sleep(REQUEST_GAP)
    _last_call[0] = True


def _shift(day: str, days: int) -> str:
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def secid(code: str) -> str:
    """东方财富 secid：沪市前缀 1，深市前缀 0。"""
    code = code.strip()
    if code.startswith(("sh", "SH")):
        return "1." + code[2:]
    if code.startswith(("sz", "SZ")):
        return "0." + code[2:]
    return ("1." if code.startswith(("6", "9")) else "0.") + code


def tx_symbol(code: str) -> str:
    """腾讯代码：sh600519 / sz300750。"""
    code = code.strip().lower()
    if code.startswith(("sh", "sz")):
        return code
    return ("sh" if code.startswith(("6", "9")) else "sz") + code


# ---------------------------------------------------------------- 东方财富
def fetch_eastmoney(code: str, start: str, end: str) -> list[dict]:
    params = {
        "secid": secid(code),
        "fields1": "f1,f2,f3,f4,f5",
        "fields2": "f51,f52,f53,f54,f55,f56,f57",
        "klt": "101",      # 日线
        "fqt": "1",        # 前复权
        "beg": start.replace("-", ""),
        "end": end.replace("-", ""),
    }
    _throttle()
    payload = _http_json(EM_API + "?" + urllib.parse.urlencode(params))
    data = payload.get("data")
    if not data or not data.get("klines"):
        raise RuntimeError("东方财富无数据")

    rows = []
    for line in data["klines"]:
        p = line.split(",")
        rows.append(
            {"date": p[0], "open": float(p[1]), "close": float(p[2]), "high": float(p[3]),
             "low": float(p[4]), "volume": float(p[5]), "amount": float(p[6])}
        )
    return rows


# ---------------------------------------------------------------- 腾讯
def _tencent_page(code: str, start: str, end: str) -> list[dict]:
    sym = tx_symbol(code)
    url = f"{TX_API}?param={sym},day,{start},{end},{TX_PAGE},qfq"
    _throttle()
    payload = _http_json(url)
    node = (payload.get("data") or {}).get(sym)
    if not node:
        raise RuntimeError("腾讯行情无数据")
    series = node.get("qfqday") or node.get("day") or []
    rows = []
    for item in series:
        # 顺序：日期, 开, 收, 高, 低, 成交量(手)
        rows.append(
            {"date": item[0], "open": float(item[1]), "close": float(item[2]),
             "high": float(item[3]), "low": float(item[4]),
             "volume": float(item[5]), "amount": 0.0}
        )
    return rows


def fetch_tencent(code: str, start: str, end: str) -> list[dict]:
    """腾讯接口单次最多 640 根，从后往前翻页直到覆盖 start。"""
    collected: list[dict] = []
    cursor_end = end
    for _ in range(20):                      # 20 页 ≈ 50 年，足够
        page = _tencent_page(code, start, cursor_end)
        if not page:
            break
        collected = page + collected
        first = page[0]["date"]
        if first <= start:
            break
        cursor_end = _shift(first, -1)
        if cursor_end < start:
            break
    if not collected:
        raise RuntimeError("腾讯翻页后仍无数据")

    # 去重 + 排序，按区间裁剪
    seen: dict[str, dict] = {}
    for r in collected:
        seen[r["date"]] = r
    out = [seen[d] for d in sorted(seen) if start <= d <= end]
    if not out:
        raise RuntimeError("腾讯返回的数据不覆盖请求区间")
    return out


# ---------------------------------------------------------------- 对外接口
def fetch_daily(code: str, start: str, end: str) -> list[dict]:
    """主源失败就切备用源。两个都失败才抛错。"""
    errors = []
    for name, fn in (("东方财富", fetch_eastmoney), ("腾讯行情", fetch_tencent)):
        try:
            rows = fn(code, start, end)
            if rows:
                return rows
        except Exception as exc:                       # noqa: BLE001
            errors.append(f"{name}: {exc}")
    raise RuntimeError("；".join(errors))


def cache_path(code: str) -> pathlib.Path:
    return CACHE / f"{code}.csv"


def load_daily(code: str, start: str, end: str, refresh: bool = False) -> list[dict]:
    """优先读缓存。区间覆盖够了就直接用，不够才重新抓。"""
    path = cache_path(code)
    if path.exists() and not refresh:
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        # 起点允许差几天：起始日可能不是交易日
        covers_start = bool(rows) and rows[0]["date"] <= _shift(start, 10)
        covers_end = bool(rows) and rows[-1]["date"] >= _shift(end, -10)
        if covers_start and covers_end:
            for r in rows:
                for k in ("open", "close", "high", "low", "volume", "amount"):
                    r[k] = float(r[k])
            return [r for r in rows if start <= r["date"] <= end]

    rows = fetch_daily(code, start, end)
    CACHE.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load_universe(codes: list[str], start: str, end: str, refresh: bool = False) -> dict[str, list[dict]]:
    """批量加载。单只失败只警告，不中断整轮回测。"""
    out: dict[str, list[dict]] = {}
    for i, code in enumerate(codes, 1):
        try:
            rows = load_daily(code, start, end, refresh=refresh)
            out[code] = rows
            print(f"  [{i:>2}/{len(codes)}] {code}  {len(rows):>5} 行  {rows[0]['date']} ~ {rows[-1]['date']}")
        except Exception as exc:
            print(f"  [{i:>2}/{len(codes)}] {code}  跳过：{exc}")
    return out
