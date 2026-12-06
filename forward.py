"""フォワードテスト (実取引なし)

設定を固定したまま、開始時点より後の「新しいデータ」だけで AI の成績を記録し続ける。
バックテストと違い、結果を見て設定を調整することができないので、最も信頼できる検証になる。

仕組み:
- 初回実行時に config.json を forward/frozen_config.json に固定し、その時刻を開始時刻にする。
  以後は config.json を変えてもフォワードテストには影響しない (変えた場合は警告を出す)。
- 1時間足の価格を forward/prices_*.csv に追記保存する (Yahoo は直近 730 日しか返さないため、
  過去分を消さずに貯め続ける)。まだ確定していない最新の足は使わない。
- 毎回、貯めた全データで AI を最初から動かし直し、開始時刻以降にエントリーした取引だけを成績にする。
  前回記録した取引が変わっていたら (データの修正など) 警告を出す。
- 同じルールのランダム売買 200 回とも比べる。

使い方 (1日1回程度、何度実行してもよい):
    .venv\\Scripts\\python forward.py
    .venv\\Scripts\\python forward.py --reset    # 設定を固定し直して最初からやり直す (記録は退避)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from fx_sim.data import fetch_prices
from fx_sim.evaluation import compare_to_random, period_stats, random_baseline
from fx_sim.simulator import run_backtest
from main import ROOT, fetch_externals, fetch_train_pairs

FWD_DIR = ROOT / "forward"
FROZEN = FWD_DIR / "frozen_config.json"
HISTORY = FWD_DIR / "history.csv"
TRADES = FWD_DIR / "trades.csv"
REPORT = FWD_DIR / "report.md"
NOTIFY = FWD_DIR / "notify.json"   # 通知 (notify_forward.ps1) に表示する文

log = logging.getLogger("fx_sim")


def _hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def setup_logging():
    FWD_DIR.mkdir(exist_ok=True)
    logger = logging.getLogger("fx_sim")
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(FWD_DIR / "forward.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)
    # 取引ごとの細かいログは不要 (毎回全期間を計算し直すため)。警告以上だけ残す
    fh.setLevel(logging.WARNING)
    logger.addHandler(logging.StreamHandler())
    logger.handlers[-1].setLevel(logging.WARNING)


def freeze_config(reset: bool) -> dict:
    """初回 (または --reset) は config.json を固定する。以後は固定した設定を返す。"""
    if reset and FWD_DIR.exists():
        backup = ROOT / f"forward_old_{datetime.now():%Y%m%d_%H%M%S}"
        shutil.move(str(FWD_DIR), backup)
        print(f"これまでの記録を {backup.name} に退避しました")
    FWD_DIR.mkdir(exist_ok=True)
    current = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if FROZEN.exists():
        frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
        if _hash(current) != frozen["config_hash"]:
            log.warning("config.json は固定時から変わっていますが、フォワードテストは固定した設定で続けます")
        return frozen
    now = pd.Timestamp.now(tz="UTC").ceil("h")  # 次の足の開始時刻から記録
    cfg = {**current, "holdout_start": None}     # フォワードでは最終テスト期間の切り落としはしない
    frozen = {"forward_start": now.isoformat(), "frozen_at": datetime.now().isoformat(timespec="seconds"),
              "config_hash": _hash(current), "config": cfg}
    FROZEN.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"設定を固定しました。{now:%Y-%m-%d %H:%M} UTC 以降の取引を記録します")
    return frozen


def update_price_store(symbol: str, interval: str, period: str) -> pd.DataFrame:
    """最新の価格を取得し、保存済みの価格に追記する。確定していない最新の足は除く。"""
    safe = symbol.replace("=", "_").replace("/", "_")
    store = FWD_DIR / f"prices_{safe}_{interval}.csv"
    new = fetch_prices(symbol, interval, period)
    if store.exists():
        old = pd.read_csv(store, index_col="time", parse_dates=["time"])
        old.index = pd.to_datetime(old.index, utc=True)
        df = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    else:
        df = new
    bar = pd.Timedelta(interval)  # "1h" -> 1時間, "1d" -> 1日
    df = df[df.index + bar <= pd.Timestamp.now(tz="UTC")]  # 終値が確定した足だけ
    df.to_csv(store)
    return df


def main():
    ap = argparse.ArgumentParser(description="AI FX フォワードテスト (実取引なし)")
    ap.add_argument("--reset", action="store_true", help="設定を固定し直して最初からやり直す")
    args = ap.parse_args()

    setup_logging()
    frozen = freeze_config(args.reset)
    cfg = frozen["config"]
    start = pd.Timestamp(frozen["forward_start"])

    print(f"価格データ更新中: {cfg['symbol']} {cfg['interval']} ...")
    df = update_price_store(cfg["symbol"], cfg["interval"], cfg["period"])
    externals = fetch_externals(cfg)
    train_pairs = fetch_train_pairs(cfg)
    print(f"データ: {df.index[0]:%Y-%m-%d} ～ {df.index[-1]:%Y-%m-%d %H:%M} UTC ({len(df)}本)。AI 実行中 ...")

    broker, decisions, equity, _ = run_backtest(df, cfg, externals or None, train_pairs or None)
    all_trades = pd.DataFrame([t.to_dict() for t in broker.trades])
    if len(all_trades):
        fwd = all_trades[pd.to_datetime(all_trades.entry_time) >= start].reset_index(drop=True)
    else:
        fwd = all_trades
    # 最後の取引はデータ末尾で強制決済されたもの (=まだ保有中) かもしれない
    open_pos = bool(len(fwd)) and fwd.iloc[-1]["exit_reason"] == "END_OF_DATA"
    closed = fwd[fwd.exit_reason != "END_OF_DATA"] if len(fwd) else fwd

    # 前回記録した決済済み取引が変わっていないか確認
    if TRADES.exists() and len(closed):
        prev = pd.read_csv(TRADES, encoding="utf-8-sig")
        prev = prev[prev.exit_reason != "END_OF_DATA"]
        cols = ["side", "entry_time", "exit_time", "pnl_jpy"]
        n = min(len(prev), len(closed))
        if n and not prev[cols].head(n).astype(str).reset_index(drop=True).equals(
                closed[cols].head(n).astype(str).reset_index(drop=True)):
            log.warning("前回記録した取引の一部が変わりました (価格データの修正などの可能性)")
    fwd.to_csv(TRADES, index=False, encoding="utf-8-sig")

    row = {"run_time": datetime.now().isoformat(timespec="seconds"),
           "data_end": str(df.index[-1]), "forward_start": str(start),
           "forward_bars": int((df.index >= start).sum()),
           "closed_trades": len(closed), "open_position": open_pos}
    if (equity.index >= start).sum() >= 2:
        ps = period_stats(closed, equity, start)
        row.update({"net_profit_jpy": ps["net_profit_jpy"], "max_drawdown_pct": ps["max_drawdown_pct"],
                    "win_rate_pct": ps.get("win_rate_pct"), "profit_factor": ps.get("profit_factor")})
        if len(closed):
            rand = random_baseline(df, cfg, start, closed, cfg.get("random_baseline_runs", 200),
                                   cfg.get("random_seed", 42))
            row.update(compare_to_random(ps["net_profit_jpy"], rand))
    prev = pd.read_csv(HISTORY, encoding="utf-8-sig") if HISTORY.exists() else pd.DataFrame()
    # 「その日の結果」= 前日までの最後の実行からの増減 (同じ日に何度実行しても変わらない)
    today = datetime.now().date().isoformat()
    before = prev[prev.run_time.astype(str).str[:10] < today] if len(prev) else prev
    write_notify(row, before.iloc[-1].to_dict() if len(before) else None)
    hist = pd.concat([prev, pd.DataFrame([row])], ignore_index=True)
    hist.to_csv(HISTORY, index=False, encoding="utf-8-sig")

    write_report(frozen, row, closed)
    print(REPORT.read_text(encoding="utf-8"))


def write_notify(row: dict, prev: dict | None):
    """前回の実行からの増減 (= その日の結果) と累計を、通知用の短い文にして保存する。"""
    def num(d, k):
        v = (d or {}).get(k)
        return 0 if v is None or pd.isna(v) else v
    n, pnl = int(num(row, "closed_trades")), round(num(row, "net_profit_jpy"))
    dn, dpnl = n - int(num(prev, "closed_trades")), pnl - round(num(prev, "net_profit_jpy"))
    data_end = pd.Timestamp(row["data_end"]).tz_convert("Asia/Tokyo")
    if dn:
        today = f"前日から: {dn}回決済 {dpnl:+,}円"
    else:
        today = "前日から: 新しい決済なし"
    if row.get("open_position"):
        today += "（保有中あり）"
    total = f"累計: {n}回 {pnl:+,}円"
    if row.get("random_beats_ai_pct") is not None and not pd.isna(row.get("random_beats_ai_pct")):
        total += f" / ランダム≧AI {row['random_beats_ai_pct']}%"
    NOTIFY.write_text(json.dumps({
        "title": f"FX フォワードテスト（{data_end:%m/%d %H:%M} までのデータ）",
        "line1": today, "line2": total}, ensure_ascii=False), encoding="utf-8")


def write_report(frozen: dict, row: dict, closed: pd.DataFrame):
    cfg = frozen["config"]
    days = row["forward_bars"] / 24
    lines = [
        "# フォワードテスト（実取引なし）", "",
        f"- 開始: {frozen['forward_start'][:16].replace('T', ' ')} UTC（設定を固定した時点。これ以降の新しいデータだけで評価）",
        f"- 設定: {cfg['pair_name']} {cfg['interval']}・ラベル {cfg.get('label_mode')}・"
        f"損切り/利確 {cfg.get('stop_mode', 'fixed')} {cfg['stop_loss_pips']}/{cfg['take_profit_pips']}pips・"
        f"{cfg['trade_units']:,}通貨（`forward/frozen_config.json`）",
        f"- 最終データ: {row['data_end'][:16]} UTC（経過 {row['forward_bars']}本 ≒ {days:.1f}日分の足）",
        f"- 最終更新: {row['run_time'].replace('T', ' ')}", "",
    ]
    if not row["closed_trades"]:
        lines.append("まだ決済済みの取引はありません。" + ("（保有中のポジションあり）" if row["open_position"] else ""))
    else:
        lines += [
            "| 項目 | 値 |", "|---|---|",
            f"| 決済済み取引 | {row['closed_trades']}回{'（ほかに保有中1件）' if row['open_position'] else ''} |",
            f"| 純損益 | {row['net_profit_jpy']:+,}円 |",
            f"| 勝率 | {row.get('win_rate_pct')}% |",
            f"| プロフィットファクター | {row.get('profit_factor')} |",
            f"| 最大ドローダウン | {row['max_drawdown_pct']}% |",
            f"| ランダム売買の平均 / 上位5% | {row['random_mean_net_jpy']:+,}円 / {row['random_p95_net_jpy']:+,}円 |",
            f"| ランダムが AI 以上に稼いだ割合 | {row['random_beats_ai_pct']}% |", "",
            "判断の目安: 「ランダムが AI 以上に稼いだ割合」が 5% 未満なら偶然では説明しにくい。"
            "取引が少ないうちは大きくぶれるので、数百回たまるまでは結論を出さない。",
        ]
        recent = closed.tail(10)[["entry_time", "side", "exit_reason", "pips", "pnl_jpy"]]
        lines += ["", "## 直近の取引（最大10件）", "", "| エントリー | 売買 | 決済理由 | pips | 損益(円) |",
                  "|---|---|---|---|---|"]
        lines += [f"| {r.entry_time[:16]} | {r.side} | {r.exit_reason} | {r.pips:+.1f} | {r.pnl_jpy:+,.0f} |"
                  for r in recent.itertuples()]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
