"""FX シミュレータ (AI 仮想運用バックテスト)

実データを無料 API (Yahoo Finance) から取得し、機械学習 AI が売買判断した結果を
仮想口座で損益計算する。実際の取引・発注は一切行わない。

使い方:
    .venv\\Scripts\\python main.py                 # config.json の設定で実行
    .venv\\Scripts\\python main.py --interval 1d --period 10y
    .venv\\Scripts\\python main.py --config my_config.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from fx_sim.data import fetch_prices
from fx_sim.evaluation import (apply_holdout, compare_to_random, holdout_start, period_stats,
                               random_baseline)
from fx_sim.simulator import run_backtest

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"

LABELS = {
    "pair": "通貨ペア", "interval": "足種", "test_start": "検証開始", "test_end": "検証終了",
    "bars_tested": "検証本数", "ai_retrain_count": "AI再学習回数",
    "initial_balance_jpy": "初期資金(円)", "final_balance_jpy": "最終残高(円)",
    "net_profit_jpy": "純損益(円)", "return_pct": "収益率(%)", "max_drawdown_pct": "最大ドローダウン(%)",
    "num_trades": "取引回数", "num_buy": "買い回数", "num_sell": "売り回数", "win_rate_pct": "勝率(%)",
    "gross_profit_jpy": "総利益(円)", "gross_loss_jpy": "総損失(円)", "profit_factor": "プロフィットファクター",
    "avg_pnl_jpy": "平均損益/取引(円)", "total_pips": "合計pips", "max_win_jpy": "最大利益(円)",
    "max_loss_jpy": "最大損失(円)", "exit_reasons": "決済理由の内訳",
    "ai_direction_accuracy_pct": "AI方向予測の的中率(%)",
    "benchmark_buy_and_hold_jpy": "参考: 同数量を買い持ちした場合の損益(円)",
    "skipped_no_margin": "資金不足で見送った回数",
    "avg_effective_leverage": "平均実効レバレッジ(倍)",
    "max_effective_leverage_used": "最大実効レバレッジ(倍)",
    "min_equity_jpy": "期間中の最低資産(円)",
    "ai_auc": "AI予測のAUC(0.5=当てずっぽう)",
    "label_mode": "正解ラベル方式",
    "num_features": "特徴量の数",
    "external_symbols": "他市場データ",
    "period_start": "期間開始", "period_end": "期間終了",
    "random_runs": "ランダム売買の試行回数",
    "random_mean_net_jpy": "ランダム売買の平均損益(円)",
    "random_p95_net_jpy": "ランダム売買の上位5%ライン(円)",
    "random_mean_trades": "ランダム売買の平均取引回数",
    "random_beats_ai_pct": "ランダムがAI以上に稼いだ割合(%)",
    "holdout_used": "最終テスト期間",
    "train_pairs": "学習に加えた他ペア",
    "last_train_rows": "最後の学習のデータ行数",
}


def fetch_train_pairs(cfg: dict, final: bool = False) -> dict[str, pd.DataFrame]:
    """config の train_pairs (学習にだけ使う他の円ペア) の価格を取得する。取得できないペアは外して続行。"""
    out = {}
    for sym in cfg.get("train_pairs") or {}:
        if not sym.endswith("JPY=X"):
            logging.getLogger("fx_sim").warning("%s は円ペアではないため除外 (損益・pips は円ペア前提)", sym)
            continue
        try:
            out[sym] = apply_holdout(fetch_prices(sym, cfg["interval"], cfg["period"]), cfg, final)
        except Exception as e:
            logging.getLogger("fx_sim").warning("学習用ペア %s を取得できないため除外: %s", sym, e)
    return out


def evaluate(df, cfg, trades, equity, stats, final: bool) -> dict:
    """ランダム売買との比較 (と、final なら最終テスト期間だけの成績) を stats に追加する。"""
    hs = holdout_start(cfg)
    if final and hs is not None and hs > equity.index[0]:
        start = hs
        for k, v in period_stats(trades, equity, hs).items():
            stats[f"holdout_{k}"] = v
        ai_net = stats["holdout_net_profit_jpy"]
        stats["holdout_used"] = f"{hs:%Y-%m-%d} 以降 (--final)"
    else:
        start = equity.index[0]
        ai_net = stats["net_profit_jpy"]
        stats["holdout_used"] = f"{hs:%Y-%m-%d} 以降は未使用" if hs is not None else "なし"
    period_trades = trades[pd.to_datetime(trades.entry_time) >= start] if len(trades) else trades
    rand = random_baseline(df, cfg, start, period_trades, cfg.get("random_baseline_runs", 200),
                           cfg.get("random_seed", 42))
    stats.update(compare_to_random(ai_net, rand))
    return stats


def fetch_externals(cfg: dict) -> dict[str, pd.DataFrame]:
    """config の external_symbols に書いた他市場の価格を取得する。取得できない銘柄は外して続行。"""
    out = {}
    for sym in cfg.get("external_symbols") or []:
        try:
            out[sym] = fetch_prices(sym, cfg["interval"], cfg["period"])
        except Exception as e:
            logging.getLogger("fx_sim").warning("他市場データ %s を取得できないため除外: %s", sym, e)
    return out


def setup_logging(run_dir: Path):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    logger = logging.getLogger("fx_sim")
    logger.setLevel(logging.DEBUG)
    fh = logging.FileHandler(run_dir / "simulation.log", encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.DEBUG)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.setLevel(logging.WARNING)  # 画面には警告と最終結果のみ (詳細はログファイル)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def format_summary(stats: dict) -> str:
    lines = ["=" * 56, " AI FX 仮想運用シミュレーション結果 (実取引なし)", "=" * 56]
    for k, v in stats.items():
        base = k[len("holdout_"):] if k.startswith("holdout_") and k != "holdout_used" else k
        if isinstance(v, (int, float)) and not isinstance(v, bool) and base.endswith("_jpy"):
            signed = ("net_profit_jpy", "benchmark_buy_and_hold_jpy",
                      "random_mean_net_jpy", "random_p95_net_jpy")
            v = f"{v:+,}" if base in signed else f"{v:,}"
        label = LABELS.get(base, base)
        if base != k:
            label = "【最終テスト】" + label
        lines.append(f"{label:<28}: {v}")
    lines.append("=" * 56)
    return "\n".join(lines)


def save_chart(equity: pd.DataFrame, trades: pd.DataFrame, path: Path, title: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                       gridspec_kw={"height_ratios": [2, 1]})
        ax1.plot(equity.index, equity["close"], lw=0.8, color="#555")
        if len(trades):
            for side, color, marker in (("BUY", "#1a7f37", "^"), ("SELL", "#cf222e", "v")):
                t = trades[trades.side == side]
                ax1.scatter(pd.to_datetime(t.entry_time), t.entry_price, s=10, c=color,
                            marker=marker, label=f"{side} エントリー")
            ax1.legend(loc="upper left")
        ax1.set_title(f"{title} 価格と AI の売買ポイント")
        ax2.plot(equity.index, equity["equity_jpy"], lw=1, color="#0969da")
        ax2.axhline(equity["equity_jpy"].iloc[0], color="#999", lw=0.8, ls="--")
        ax2.set_title("仮想口座の資産推移 (円)")
        ax2.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
    except Exception as e:
        logging.getLogger("fx_sim").warning("グラフ作成に失敗: %s", e)


def append_history(stats: dict, run_id: str, cfg: dict):
    """全実行の結果を 1 行ずつ追記する (設定違いの比較用)。"""
    row = {"run_id": run_id, **{k: v for k, v in stats.items() if k != "exit_reasons"},
           "buy_threshold": cfg["buy_threshold"], "sell_threshold": cfg["sell_threshold"],
           "stop_loss_pips": cfg["stop_loss_pips"], "take_profit_pips": cfg["take_profit_pips"],
           "horizon_bars": cfg["horizon_bars"], "spread_pips": cfg["spread_pips"],
           "min_ev_pips": cfg.get("min_ev_pips"),
           "trade_units": cfg["trade_units"],
           "max_effective_leverage": cfg.get("max_effective_leverage"),
           "losscut_level_pct": cfg.get("losscut_level_pct")}
    path = LOG_DIR / "run_history.csv"
    new = pd.DataFrame([row])
    if path.exists():  # 列が増えてもずれないよう、読み込んで結合してから書き直す
        new = pd.concat([pd.read_csv(path, encoding="utf-8-sig"), new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser(description="AI FX 仮想運用シミュレータ (実取引なし)")
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--interval", help="足種 (例: 1h, 1d)")
    ap.add_argument("--period", help="取得期間 (例: 730d, 5y, 10y)")
    ap.add_argument("--final", action="store_true",
                    help="最終テスト期間 (holdout_start 以降) も使って評価する。設定を決め終えてから 1 回だけ使う")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.interval:
        cfg["interval"] = args.interval
    if args.period:
        cfg["period"] = args.period

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = LOG_DIR / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logging(run_dir)
    log.info("設定: %s", json.dumps(cfg, ensure_ascii=False))
    (run_dir / "config_used.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                                              encoding="utf-8")

    print(f"価格データ取得中: {cfg['symbol']} {cfg['interval']} {cfg['period']} ...")
    df = apply_holdout(fetch_prices(cfg["symbol"], cfg["interval"], cfg["period"]), cfg, args.final)
    print(f"取得完了: {len(df)}本 ({df.index[0]} ～ {df.index[-1]})。AI シミュレーション実行中 ...")

    externals = fetch_externals(cfg)
    if externals:
        print(f"他市場データ: {', '.join(externals)}")
    train_pairs = fetch_train_pairs(cfg, args.final)
    if train_pairs:
        print(f"学習に加える他ペア: {', '.join(train_pairs)}")
    broker, decisions, equity, stats = run_backtest(df, cfg, externals, train_pairs)

    trades = pd.DataFrame([t.to_dict() for t in broker.trades])
    print("ランダム売買との比較を計算中 ...")
    stats = evaluate(df, cfg, trades, equity, stats, args.final)
    trades.to_csv(run_dir / "trades.csv", index=False, encoding="utf-8-sig")
    decisions.to_csv(run_dir / "ai_decisions.csv", index=False, encoding="utf-8-sig")
    equity.to_csv(run_dir / "equity.csv", encoding="utf-8-sig")
    (run_dir / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    summary = format_summary(stats)
    (run_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    log.info("\n%s", summary)
    save_chart(equity, trades, run_dir / "equity_chart.png", cfg["pair_name"])
    append_history(stats, run_id, cfg)

    print(summary)
    print(f"ログ出力先: {run_dir}")


if __name__ == "__main__":
    main()
