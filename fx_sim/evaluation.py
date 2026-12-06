"""改良が本当に効いたかを測るための物差し。

1. 最終テスト期間の分離 (holdout)
   config の holdout_start 以降のデータは、普段の実行では読み込まない (AI にも人にも見せない)。
   設定を決め終えたら `--final` を付けて 1 回だけ、その期間の成績を確認する。

2. ランダム売買との比較
   同じ損切り/利確/保有時間/数量のルールで、売買の方向とタイミングだけをランダムにした取引を
   多数回シミュレーションする。AI がランダムより明確に良くなければ、AI の効果とは言えない。
   (AI のモデルは乱数を使わない設定なので毎回同じ結果になる。ばらつきはランダム側で測る)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .broker import VirtualBroker
from .features import stop_distances


# ---------------------------------------------------------------- 最終テスト期間
def holdout_start(cfg: dict) -> pd.Timestamp | None:
    s = cfg.get("holdout_start")
    return pd.Timestamp(s, tz="UTC") if s else None


def apply_holdout(df: pd.DataFrame, cfg: dict, final: bool) -> pd.DataFrame:
    """普段 (final=False) は最終テスト期間を切り落とす。final=True なら全期間を返す。"""
    hs = holdout_start(cfg)
    if hs is None or final:
        return df
    return df[df.index < hs]


# ---------------------------------------------------------------- 期間別の成績
def period_stats(trades: pd.DataFrame, equity: pd.DataFrame, start=None) -> dict:
    """start 以降にエントリーした取引と、その期間の資産推移だけで成績を出す。"""
    if start is not None:
        trades = trades[pd.to_datetime(trades.entry_time) >= start] if len(trades) else trades
        equity = equity[equity.index >= start]
    eq = equity["equity_jpy"]
    s = {"period_start": str(equity.index[0])[:10], "period_end": str(equity.index[-1])[:10],
         "net_profit_jpy": round(float(trades.pnl_jpy.sum())) if len(trades) else 0,
         "return_pct": round((eq.iloc[-1] / eq.iloc[0] - 1) * 100, 2),
         "max_drawdown_pct": round(float((eq / eq.cummax() - 1).min()) * 100, 2),
         "num_trades": len(trades)}
    if len(trades):
        gp = trades.pnl_jpy[trades.pnl_jpy > 0].sum()
        gl = -trades.pnl_jpy[trades.pnl_jpy <= 0].sum()
        s["win_rate_pct"] = round(float((trades.pnl_jpy > 0).mean()) * 100, 2)
        s["profit_factor"] = round(float(gp / gl), 3) if gl > 0 else None
    return s


# ---------------------------------------------------------------- ランダム売買
def _size_units(units, min_units, balance, price, max_leverage, max_eff_lev):
    if balance <= 0:
        return 0
    lev_cap = max_leverage if max_eff_lev is None else min(max_eff_lev, max_leverage)
    cap = int(balance * lev_cap / price // min_units * min_units)
    return min(units, cap)


def random_baseline(df: pd.DataFrame, cfg: dict, start, ai_trades: pd.DataFrame,
                    n_runs: int = 200, seed: int = 0) -> pd.DataFrame:
    """start 以降でランダム売買を n_runs 回行い、各回の成績を返す。

    取引頻度は AI に合わせる: ノーポジションの足ごとに、AI と同じくらいの確率で新規エントリーする。
    決済は損切り・利確・保有時間上限のみ (AI の「反対シグナル決済」はランダムには無いため)。
    AI と同じく、足の終値で決めた注文は次の足の始値で約定させる。
    """
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    times = df.index
    start_bar = int(np.searchsorted(times, start))
    n = len(df)
    test_bars = n - start_bar
    if len(ai_trades):
        flat_bars = max(test_bars - int(ai_trades.hold_bars.sum()), 1)
        entry_prob = min(len(ai_trades) / flat_bars, 1.0)
    else:
        entry_prob = 0.0

    units, min_units = cfg["trade_units"], cfg.get("min_trade_units", 1000)
    max_eff = cfg.get("max_effective_leverage")
    sl_arr, tp_arr = stop_distances(df, cfg)  # AI と同じ損切り幅・利確幅 (固定 or ATR 連動)
    max_hold = cfg["max_hold_bars"]
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_runs):
        b = VirtualBroker(cfg["initial_balance_jpy"], cfg["pip_size"], cfg["spread_pips"],
                          max_leverage=cfg.get("max_leverage", 25),
                          losscut_level_pct=cfg.get("losscut_level_pct", 100))
        rnd = rng.random(n)
        sides = rng.choice((-1, 1), size=n)
        close_next = open_next = False
        for t in range(start_bar, n):
            # 前の足で決めた注文を始値で約定
            if close_next and b.position is not None:
                b.close_at_mid(o[t], times[t], t, "TIME_EXIT")
            if open_next and b.position is None:
                u = _size_units(units, min_units, b.balance, o[t], b.max_leverage, max_eff)
                if u >= min_units and not np.isnan(sl_arr[t - 1]):
                    # 前の足の終値時点の幅で注文 (AI と同じタイミング)
                    b.open(int(sides[t]), u, o[t], times[t], t, sl_arr[t - 1], tp_arr[t - 1], 0.5)
            close_next = open_next = False
            if b.position is not None:
                b.check_stops(o[t], h[t], l[t], times[t], t)
            # この足の終値で次の注文を決める
            if t < n - 1:
                p = b.position
                close_next = p is not None and t - p.entry_bar + 1 >= max_hold
                open_next = (p is None or close_next) and rnd[t] < entry_prob
        if b.position is not None:
            b.close_at_mid(c[-1], times[-1], n - 1, "END_OF_DATA")
        pnl = np.array([tr.pnl_jpy for tr in b.trades])
        gl = -pnl[pnl <= 0].sum()
        rows.append({"net_profit_jpy": float(pnl.sum()), "num_trades": len(pnl),
                     "win_rate_pct": float((pnl > 0).mean() * 100) if len(pnl) else np.nan,
                     "profit_factor": float(pnl[pnl > 0].sum() / gl) if gl > 0 else np.nan})
    return pd.DataFrame(rows)


def compare_to_random(ai_net_profit: float, rand: pd.DataFrame) -> dict:
    """AI の純損益がランダム売買の分布のどこにいるか。

    random_beats_ai_pct はランダムが AI 以上に稼いだ割合。5% 未満なら「偶然では説明しにくい」目安。
    """
    r = rand["net_profit_jpy"]
    return {
        "random_runs": len(r),
        "random_mean_net_jpy": round(float(r.mean())),
        "random_p95_net_jpy": round(float(r.quantile(0.95))),
        "random_mean_trades": round(float(rand["num_trades"].mean())),
        "random_beats_ai_pct": round(float((r >= ai_net_profit).mean()) * 100, 1),
    }
