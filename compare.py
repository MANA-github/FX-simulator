"""AI の改良パターンを同じ条件で比べる (1時間足・日足)。結果は logs/compare_日時/ に出力する。

比較セット (--set):
  pairs (既定): 学習データ
    B. USD/JPY のみで学習
    F. 円ペア 7 種 (USD/EUR/GBP/AUD/NZD/CAD/CHF) をまとめて学習。売買は USD/JPY のみ
  stops: 損切り・利確幅
    B. 固定幅    : 損切り 30pips / 利確 60pips
    E. ATR 連動  : 損切り ATR×1.5 / 利確 ATR×3.0 (値動きが大きい時ほど広い)
  features: 正解ラベルと他市場データ
    A. 元のまま  : 正解 = 4本後に上がったか / 特徴量 = USD/JPY のみ
    B. ラベル変更: 正解 = 損切りより先に利確に届いたか (売買ルールと同じ)
    C. 他市場追加: A + 米10年債・VIX・ドル指数・S&P500・日経平均
    D. 両方      : B + C

使い方:
    .venv\Scripts\python compare.py
    .venv\Scripts\python compare.py --set features --only 1h
"""
from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from fx_sim.data import fetch_prices
from fx_sim.evaluation import apply_holdout
from fx_sim.simulator import run_backtest
from main import LOG_DIR, ROOT, evaluate, fetch_externals, fetch_train_pairs, setup_logging

EXTERNALS = ["^TNX", "^VIX", "DX-Y.NYB", "^GSPC", "^N225"]
# 学習に加える他の円ペアと、ラベル作成に使うスプレッド (pips、国内業者の一般的な水準)
TRAIN_PAIRS = {"EURJPY=X": 0.5, "GBPJPY=X": 1.0, "AUDJPY=X": 0.6, "NZDJPY=X": 1.2,
               "CADJPY=X": 1.4, "CHFJPY=X": 1.5}
# 比較セット: {セット名: [(パターン名, 設定の上書き, 他市場データを使うか)]}
VARIANT_SETS = {
    # 正解ラベルと他市場データの比較 (2026-11-12, 11-20)
    "features": [
        ("A_元のまま", {"label_mode": "direction", "stop_mode": "fixed"}, False),
        ("B_ラベル変更", {"label_mode": "barrier", "stop_mode": "fixed"}, False),
        ("C_他市場追加", {"label_mode": "direction", "stop_mode": "fixed"}, True),
        ("D_両方", {"label_mode": "barrier", "stop_mode": "fixed"}, True),
    ],
    # 学習データ: USD/JPY だけ vs 円ペア 7 種をまとめて学習 (売買は USD/JPY のみ) (2026-11-20)
    "pairs": [
        ("B_USDJPYのみ", {"label_mode": "barrier", "stop_mode": "fixed", "train_pairs": {}}, False),
        ("F_円ペア7種", {"label_mode": "barrier", "stop_mode": "fixed",
                         "train_pairs": TRAIN_PAIRS}, False),
    ],
    # 損切り・利確幅: 固定 30/60pips と ATR 連動 (ATR×1.5 / ×3.0) の比較 (2026-11-20)
    "stops": [
        ("B_固定幅", {"label_mode": "barrier", "stop_mode": "fixed"}, False),
        ("E_ATR連動", {"label_mode": "barrier", "stop_mode": "atr"}, False),
    ],
}
TIMEFRAMES = {"1h": "730d", "1d": "20y"}


def half_returns(equity: pd.DataFrame) -> tuple[float, float]:
    """検証期間を前半・後半に分けた収益率 (%)。片方だけで稼いでいないかの確認用。"""
    eq = equity["equity_jpy"]
    mid = len(eq) // 2
    return (round((eq.iloc[mid] / eq.iloc[0] - 1) * 100, 2),
            round((eq.iloc[-1] / eq.iloc[mid] - 1) * 100, 2))


def main():
    ap = argparse.ArgumentParser(description="AI 改良パターンの比較 (実取引なし)")
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--only", choices=list(TIMEFRAMES), help="指定した足種だけ実行")
    ap.add_argument("--set", choices=list(VARIANT_SETS), default="pairs",
                    help="比較セット (pairs: 学習ペア数 / stops: 損切り・利確幅 / features: ラベル・他市場データ)")
    ap.add_argument("--final", action="store_true",
                    help="最終テスト期間 (holdout_start 以降) で評価する。設定を決め終えてから 1 回だけ使う")
    args = ap.parse_args()
    base_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    out_dir = LOG_DIR / f"compare_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir)

    rows = []
    for interval, period in TIMEFRAMES.items():
        if args.only and interval != args.only:
            continue
        cfg_tf = {**base_cfg, "interval": interval, "period": period}
        print(f"\n=== {interval} 足 ({period}) データ取得中 ...")
        df = apply_holdout(fetch_prices(cfg_tf["symbol"], interval, period), base_cfg, args.final)
        variants = VARIANT_SETS[args.set]
        need_ext = any(use_ext for *_, use_ext in variants)
        externals = fetch_externals({**cfg_tf, "external_symbols": EXTERNALS}) if need_ext else {}
        need_pairs = any(ov.get("train_pairs") for _, ov, _ in variants)
        pair_data = fetch_train_pairs({**cfg_tf, "train_pairs": TRAIN_PAIRS}, args.final) if need_pairs else {}
        print(f"USD/JPY {len(df)}本 / 他市場: {', '.join(externals) or 'なし'}")

        for name, overrides, use_ext in variants:
            cfg = copy.deepcopy(cfg_tf)
            cfg.update(overrides)
            cfg["external_symbols"] = list(externals) if use_ext else []
            print(f"  {name} 実行中 ...", flush=True)
            tp_data = {k: v for k, v in pair_data.items() if k in (cfg.get("train_pairs") or {})}
            broker, _, equity, st = run_backtest(df, cfg, externals if use_ext else None, tp_data or None)
            trades = pd.DataFrame([t.to_dict() for t in broker.trades])
            st = evaluate(df, cfg, trades, equity, st, args.final)
            h1, h2 = half_returns(equity)
            rows.append({
                "足種": interval, "パターン": name,
                "検証期間": f"{st['test_start'][:10]}～{st['test_end'][:10]}",
                "純損益(円)": st["net_profit_jpy"], "収益率(%)": st["return_pct"],
                "前半(%)": h1, "後半(%)": h2,
                "最大DD(%)": st["max_drawdown_pct"], "取引数": st["num_trades"],
                "勝率(%)": st.get("win_rate_pct"), "PF": st.get("profit_factor"),
                "平均損益/取引(円)": st.get("avg_pnl_jpy"), "AUC": st.get("ai_auc"),
                "特徴量数": st["num_features"],
                "学習行数": st["last_train_rows"],
                "ランダム平均(円)": st["random_mean_net_jpy"],
                "ランダム上位5%(円)": st["random_p95_net_jpy"],
                "ランダム≧AI(%)": st["random_beats_ai_pct"],
            })
            if args.final:
                rows[-1].update({"最終テスト損益(円)": st.get("holdout_net_profit_jpy"),
                                 "最終テストPF": st.get("holdout_profit_factor"),
                                 "最終テスト取引数": st.get("holdout_num_trades")})
            tag = f"{interval}_{name}"
            trades.to_csv(
                out_dir / f"trades_{tag}.csv", index=False, encoding="utf-8-sig")
            (out_dir / f"summary_{tag}.json").write_text(
                json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "comparison.csv", index=False, encoding="utf-8-sig")
    md = ["# AI 改良パターンの比較" + ("（最終テスト）" if args.final else ""), "",
          "ランダム≧AI(%): 同じルールでランダムに売買した 200 回のうち、AI 以上に稼いだ割合。"
          "5% 未満なら偶然では説明しにくい目安。" + ("" if args.final else
          f" 最終テスト期間（{base_cfg.get('holdout_start')} 以降）は使っていない。"), "",
          f"設定: {Path(args.config).name}（初期資金 {base_cfg['initial_balance_jpy']:,}円・"
          f"{base_cfg['trade_units']:,}通貨・損切り {base_cfg['stop_loss_pips']}pips・"
          f"利確 {base_cfg['take_profit_pips']}pips）", "",
          "| " + " | ".join(table.columns) + " |",
          "|" + "---|" * len(table.columns)]
    for _, r in table.iterrows():
        md.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    (out_dir / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n", table.drop(columns=["検証期間"]).to_string(index=False))
    print(f"\n比較結果: {out_dir}")


if __name__ == "__main__":
    main()
