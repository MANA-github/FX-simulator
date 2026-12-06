"""バックテスト本体: 足を 1 本ずつ進め、AI の判断で仮想売買する。"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .ai_model import TradingAI
from .broker import VirtualBroker
from .features import (build_barrier_labels, build_external_features, build_features,
                       build_labels, stop_distances)

log = logging.getLogger("fx_sim")


def _make_features(df: pd.DataFrame, cfg: dict, externals) -> tuple[pd.DataFrame, list[str]]:
    feats = build_features(df)
    optional_cols = []
    if externals:
        intraday = not cfg["interval"].endswith(("d", "wk", "mo"))
        ext = build_external_features(df.index, externals, intraday)
        optional_cols = list(ext.columns)
        feats = pd.concat([feats, ext], axis=1)
    return feats, optional_cols


def _make_labels(df: pd.DataFrame, cfg: dict, spread: float) -> tuple[dict[str, pd.Series], int]:
    """正解ラベルと、その結果が確定するまでの本数を返す。spread はそのペアのスプレッド (pips)。"""
    label_mode = cfg.get("label_mode", "direction")
    if label_mode == "barrier":
        sl_arr, tp_arr = stop_distances(df, cfg)
        long_lab, short_lab = build_barrier_labels(df, sl_arr, tp_arr, cfg["max_hold_bars"],
                                                   cfg["pip_size"], spread)
        return {"long": long_lab, "short": short_lab}, cfg["max_hold_bars"]
    if label_mode == "direction":
        return {"up": build_labels(df, cfg["horizon_bars"])}, cfg["horizon_bars"]
    raise ValueError(f"label_mode が不正です: {label_mode} (direction / barrier)")


def run_backtest(df: pd.DataFrame, cfg: dict, externals: dict[str, pd.DataFrame] | None = None,
                 train_pairs: dict[str, pd.DataFrame] | None = None):
    """externals: 他市場の価格 {ティッカー: OHLC}。None なら USD/JPY 自身の指標だけで学習。
    train_pairs: 学習にだけ使う他の通貨ペアの価格 {ティッカー: OHLC}。売買するのは df のペアだけ。"""
    feats, optional_cols = _make_features(df, cfg, externals)
    label_mode = cfg.get("label_mode", "direction")
    pip, spread = cfg["pip_size"], cfg["spread_pips"]
    sl_arr, tp_arr = stop_distances(df, cfg)  # 足ごとの損切り幅・利確幅 (pips)
    atr_mode = cfg.get("stop_mode", "fixed") == "atr"
    labels, horizon = _make_labels(df, cfg, spread)
    min_ev = cfg.get("min_ev_pips", 2.0)
    min_ev_atr = cfg.get("min_ev_atr", 0.1)
    atr_for_ev = (sl_arr / cfg["sl_atr_mult"]) if atr_mode else None

    ai = TradingAI(feats, labels, horizon, cfg["train_window_bars"],
                   cfg["min_train_bars"], cfg.get("random_seed", 42), optional_cols)
    pair_spreads = cfg.get("train_pairs") or {}
    for sym, pdf in (train_pairs or {}).items():
        p_feats, _ = _make_features(pdf, cfg, externals)
        p_labels, _ = _make_labels(pdf, cfg, pair_spreads.get(sym, spread))
        ai.add_pool(p_feats, p_labels, horizon)
    broker = VirtualBroker(cfg["initial_balance_jpy"], cfg["pip_size"], cfg["spread_pips"],
                           max_leverage=cfg.get("max_leverage", 25),
                           losscut_level_pct=cfg.get("losscut_level_pct", 100))
    min_units = cfg.get("min_trade_units", 1000)
    max_eff_lev = cfg.get("max_effective_leverage")  # None なら制限なし (証拠金の範囲内)
    skipped_no_margin = 0
    eff_levs = []

    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    times = df.index
    n = len(df)
    units = cfg["trade_units"]
    buy_th, sell_th = cfg["buy_threshold"], cfg["sell_threshold"]

    decisions, equity_rows = [], []
    preds = {name: [] for name in labels}
    last_train = -10**9
    start_bar = None
    max_hold = cfg["max_hold_bars"]
    pending = None  # 前の足の終値で決めた注文。この足の始値で約定させる

    for t in range(n):
        # 0) 前の足の終値で出した注文を、この足の始値で約定させる
        if pending is not None:
            if pending["close"] and broker.position is not None:
                _log_close(broker.close_at_mid(o[t], times[t], t, pending["close"]))
            if pending["open"] and broker.position is None:
                sig, pr, o_sl, o_tp = pending["open"]
                trade_units = _size_units(units, min_units, broker.balance, o[t],
                                          broker.max_leverage, max_eff_lev)
                if trade_units < min_units:
                    skipped_no_margin += 1
                    log.debug("資金不足のため見送り @ %s 残高 %.0f円", times[t], broker.balance)
                else:
                    eff_levs.append(trade_units * o[t] / broker.balance)
                    pos = broker.open(sig, trade_units, o[t], times[t], t, o_sl, o_tp, pr)
                    log.info("[OPEN ] %s %s %d通貨 @ %.3f (AI確率 %.1f%%) SL=%.3f TP=%.3f",
                             times[t], "BUY " if sig > 0 else "SELL", trade_units, pos.entry_price,
                             pr * 100, pos.stop_loss, pos.take_profit)
            pending = None

        # 1) 保有中ポジションの損切り/利確判定 (この足の値動きで。始値で入った足も含む)
        if broker.position is not None and t >= broker.position.entry_bar:
            tr = broker.check_stops(o[t], h[t], l[t], times[t], t)
            if tr:
                _log_close(tr)

        # 2) 定期的に AI を再学習 (この足の終値時点で確定したデータのみ)
        if t - last_train >= cfg["retrain_every_bars"]:
            if ai.retrain(t):
                last_train = t
                if start_bar is None:
                    start_bar = t
                    log.info("AI 初回学習完了。%s から仮想取引を開始します", times[t])
                log.debug("再学習 #%d @ %s", ai.train_count, times[t])

        if start_bar is None:
            continue

        # 3) AI の判断
        pred = ai.predict(t)
        signal, prob = 0, None
        rec = {"time": str(times[t]), "close": round(c[t], 5)}
        if pred is not None and label_mode == "direction":
            prob = pred["up"]
            signal = 1 if prob >= buy_th else (-1 if prob <= sell_th else 0)
            rec["ai_prob_up"] = round(prob, 4)
        elif pred is not None and not (np.isnan(sl_arr[t]) or np.isnan(tp_arr[t])):
            # 利確に届く確率から 1 回あたりの期待値 (pips) を計算し、良い方を選ぶ
            sl_pips, tp_pips = sl_arr[t], tp_arr[t]
            ev_l = pred["long"] * tp_pips - (1 - pred["long"]) * sl_pips - spread
            ev_s = pred["short"] * tp_pips - (1 - pred["short"]) * sl_pips - spread
            # 固定幅なら pips、ATR 連動なら「ATR 何本分か」で最低期待値を判定
            ok = (max(ev_l, ev_s) / atr_for_ev[t] >= min_ev_atr) if atr_mode else (max(ev_l, ev_s) >= min_ev)
            if ok:
                signal = 1 if ev_l >= ev_s else -1
                prob = pred["long"] if signal > 0 else pred["short"]
            rec.update({"ai_p_long_tp": round(pred["long"], 4), "ai_p_short_tp": round(pred["short"], 4),
                        "ev_long_pips": round(ev_l, 2), "ev_short_pips": round(ev_s, 2)})
        for name in labels:
            preds[name].append(np.nan if pred is None else pred[name])
        # 4) 注文を決める (約定は次の足の始値)
        #    決済: 保有本数が上限に達した / AI が反対方向を示した
        #    新規: ノーポジション (または今回決済する) で AI のシグナルがある
        p = broker.position
        close_reason = None
        if p is not None:
            if t - p.entry_bar + 1 >= max_hold:
                close_reason = "TIME_EXIT"
            elif signal == -p.side:
                close_reason = "REVERSE_SIGNAL"
        flat_next = p is None or close_reason is not None
        open_order = (signal, prob, sl_arr[t], tp_arr[t]) if flat_next and signal != 0 else None
        if open_order and (np.isnan(sl_arr[t]) or np.isnan(tp_arr[t])):
            open_order = None
        parts = []
        if t < n - 1 and (close_reason or open_order):
            pending = {"close": close_reason, "open": open_order}
            if close_reason:
                parts.append("ORDER_CLOSE")
            if open_order:
                parts.append("ORDER_BUY" if signal > 0 else "ORDER_SELL")
        action = "+".join(parts) or "HOLD"

        rec.update({"signal": {1: "BUY", -1: "SELL", 0: "NONE"}[signal], "action": action})
        decisions.append(rec)
        equity_rows.append({"time": times[t], "balance_jpy": broker.balance,
                            "equity_jpy": broker.equity(c[t]), "close": c[t]})

    # 最終足で強制決済
    if broker.position is not None:
        _log_close(broker.close_at_mid(c[-1], times[-1], n - 1, "END_OF_DATA"))
        equity_rows[-1]["balance_jpy"] = equity_rows[-1]["equity_jpy"] = broker.balance

    if start_bar is None:
        raise RuntimeError("学習に必要なデータが不足しています (min_train_bars を下げるか期間を延ばしてください)")

    equity = pd.DataFrame(equity_rows).set_index("time")
    stats = _stats(broker, equity, preds, labels, df, start_bar, cfg, ai.train_count)
    stats["label_mode"] = label_mode
    stats["num_features"] = feats.shape[1]
    stats["external_symbols"] = ",".join(externals) if externals else ""
    stats["train_pairs"] = ",".join(train_pairs) if train_pairs else ""
    stats["last_train_rows"] = ai.last_train_rows
    stats["skipped_no_margin"] = skipped_no_margin
    if eff_levs:
        stats["avg_effective_leverage"] = round(float(np.mean(eff_levs)), 2)
        stats["max_effective_leverage_used"] = round(float(np.max(eff_levs)), 2)
    stats["min_equity_jpy"] = round(float(equity["equity_jpy"].min()))
    return broker, pd.DataFrame(decisions), equity, stats


def _size_units(units: int, min_units: int, balance: float, price: float,
                max_leverage: float, max_eff_lev: float | None) -> int:
    """取引数量を決める。実効レバレッジ上限と必要証拠金の両方を満たすよう最小単位で切り下げる。"""
    if balance <= 0:
        return 0
    lev_cap = max_leverage if max_eff_lev is None else min(max_eff_lev, max_leverage)
    cap = int(balance * lev_cap / price // min_units * min_units)
    return min(units, cap)


def _log_close(tr):
    log.info(f"[CLOSE] {tr.exit_time} {tr.side:<4} #{tr.trade_id} @ {tr.exit_price:.3f} "
             f"{tr.exit_reason:<16} {tr.pips:+7.1f} pips  損益 {tr.pnl_jpy:+10,.0f}円  "
             f"残高 {tr.balance_after_jpy:12,.0f}円")


def _stats(broker, equity, preds, labels, df, start_bar, cfg, train_count):
    trades = pd.DataFrame([t.to_dict() for t in broker.trades])
    init = cfg["initial_balance_jpy"]
    eq = equity["equity_jpy"]
    dd = eq / eq.cummax() - 1
    s = {
        "pair": cfg["pair_name"], "interval": cfg["interval"],
        "test_start": str(equity.index[0]), "test_end": str(equity.index[-1]),
        "bars_tested": len(equity), "ai_retrain_count": train_count,
        "initial_balance_jpy": init, "final_balance_jpy": round(broker.balance),
        "net_profit_jpy": round(broker.balance - init),
        "return_pct": round((broker.balance / init - 1) * 100, 2),
        "max_drawdown_pct": round(dd.min() * 100, 2),
        "num_trades": len(trades),
    }
    if len(trades):
        wins, losses = trades[trades.pnl_jpy > 0], trades[trades.pnl_jpy <= 0]
        gp, gl = wins.pnl_jpy.sum(), -losses.pnl_jpy.sum()
        s.update({
            "num_buy": int((trades.side == "BUY").sum()), "num_sell": int((trades.side == "SELL").sum()),
            "win_rate_pct": round(len(wins) / len(trades) * 100, 2),
            "gross_profit_jpy": round(gp), "gross_loss_jpy": round(gl),
            "profit_factor": round(gp / gl, 3) if gl > 0 else None,
            "avg_pnl_jpy": round(trades.pnl_jpy.mean()),
            "total_pips": round(trades.pips.sum(), 1),
            "max_win_jpy": round(trades.pnl_jpy.max()), "max_loss_jpy": round(trades.pnl_jpy.min()),
            "exit_reasons": trades.exit_reason.value_counts().to_dict(),
        })
    # AI の予測精度 (取引とは別に、検証期間の全足で予測と正解を比べる)
    #   的中率: 確率 0.5 を境にした当たり率 / AUC: 0.5 = 当てずっぽう、1.0 = 完璧
    aucs = []
    for name, p in preds.items():
        p = np.asarray(p, dtype=float)
        lab = labels[name].iloc[start_bar:start_bar + len(p)].to_numpy()
        ok = ~np.isnan(p) & ~np.isnan(lab)
        if ok.sum() and len(np.unique(lab[ok])) == 2:
            if name == "up":
                s["ai_direction_accuracy_pct"] = round(((p[ok] >= 0.5) == (lab[ok] == 1)).mean() * 100, 2)
            aucs.append(roc_auc_score(lab[ok], p[ok]))
    if aucs:
        s["ai_auc"] = round(float(np.mean(aucs)), 4)
    # 比較用: 同じ数量を期間中ずっと買い持ちした場合 (スワップ無視)
    c = df["close"]
    s["benchmark_buy_and_hold_jpy"] = round((c.iloc[-1] - c.iloc[start_bar]) * cfg["trade_units"]
                                            - cfg["spread_pips"] * cfg["pip_size"] * cfg["trade_units"])
    return s
