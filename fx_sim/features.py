"""テクニカル指標から AI の入力特徴量を作る。すべて「その足の終値時点で分かる過去情報」のみを使う。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-diff.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l = df["close"], df["high"], df["low"]
    f = pd.DataFrame(index=df.index)

    for n in (1, 3, 6, 12, 24, 48):
        f[f"ret_{n}"] = np.log(c / c.shift(n))
    for n in (10, 20, 50, 100):
        f[f"sma_gap_{n}"] = c / c.rolling(n).mean() - 1

    f["rsi_14"] = _rsi(c, 14) / 100
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_14"] = tr.rolling(14).mean() / c
    f["vol_24"] = f["ret_1"].rolling(24).std()
    f["vol_ratio"] = f["vol_24"] / f["ret_1"].rolling(120).std()

    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["boll_z"] = (c - ma20) / sd20
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    f["range_pos_24"] = (c - l.rolling(24).min()) / (h.rolling(24).max() - l.rolling(24).min())

    idx = df.index
    f["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    f["dow"] = idx.dayofweek / 6
    return f.replace([np.inf, -np.inf], np.nan)


def build_labels(df: pd.DataFrame, horizon: int) -> pd.Series:
    """足 i の終値で判断し次の足の始値で買った場合に、horizon 本後の終値が買値より高ければ 1。

    結果が確定するのは足 i+horizon の終値なので、末尾 horizon 本は NaN。
    """
    fut = df["close"].shift(-horizon)
    entry = df["open"].shift(-1)
    lab = (fut > entry).astype(float)
    lab[fut.isna() | entry.isna()] = np.nan
    return lab


def atr_pips(df: pd.DataFrame, n: int, pip_size: float) -> np.ndarray:
    """ATR (平均的な 1 本の値幅、pips)。足 i の値は足 i の終値時点で確定している。"""
    c, h, l = df["close"], df["high"], df["low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return (tr.rolling(n).mean() / pip_size).to_numpy(dtype=float)


def stop_distances(df: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """足ごとの損切り幅・利確幅 (pips)。足 i の終値で出す注文に使う値。

    stop_mode = "fixed": 全足で stop_loss_pips / take_profit_pips
    stop_mode = "atr"  : ATR × sl_atr_mult / tp_atr_mult (値動きが大きい時ほど広くなる)
    """
    n = len(df)
    if cfg.get("stop_mode", "fixed") == "atr":
        atr = atr_pips(df, cfg.get("atr_period", 14), cfg["pip_size"])
        return atr * cfg["sl_atr_mult"], atr * cfg["tp_atr_mult"]
    if cfg.get("stop_mode", "fixed") != "fixed":
        raise ValueError(f"stop_mode が不正です: {cfg.get('stop_mode')} (fixed / atr)")
    return np.full(n, float(cfg["stop_loss_pips"])), np.full(n, float(cfg["take_profit_pips"]))


def build_barrier_labels(df: pd.DataFrame, sl_pips, tp_pips, max_hold: int,
                         pip_size: float, spread_pips: float) -> tuple[pd.Series, pd.Series]:
    """売買ルールに合わせた正解ラベル (トリプルバリア法)。

    足 i の終値で判断し、次の足 i+1 の始値で買った(売った)場合に、足 i+1 ～ i+max_hold の間に
    「損切りより先に利確に届いたか」を 1/0 で返す。
    判定は仮想ブローカーと同じ: スプレッド込み、窓開け考慮、同じ足で両方触れたら損切り扱い。
    結果が確定するのは最大 max_hold 本後なので、末尾 max_hold 本は NaN。
    sl_pips / tp_pips は数値 (全足共通) か、足ごとの配列 (ATR 連動)。幅が NaN の足は NaN。
    """
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    n = len(df)
    hs = spread_pips * pip_size / 2
    sl_arr = np.broadcast_to(np.asarray(sl_pips, dtype=float), (n,)) * pip_size
    tp_arr = np.broadcast_to(np.asarray(tp_pips, dtype=float), (n,)) * pip_size
    long_lab = np.full(n, np.nan)
    short_lab = np.full(n, np.nan)
    for i in range(n - max_hold):
        sl, tp = sl_arr[i], tp_arr[i]
        if np.isnan(sl) or np.isnan(tp):
            continue
        # 買い: エントリー Ask = 次の足の始値+hs、決済 Bid = mid-hs
        entry = o[i + 1] + hs
        res = 0.0
        for j in range(i + 1, i + max_hold + 1):
            if o[j] - hs <= entry - sl or l[j] - hs <= entry - sl:
                break
            if o[j] - hs >= entry + tp or h[j] - hs >= entry + tp:
                res = 1.0
                break
        long_lab[i] = res
        # 売り: エントリー Bid = 次の足の始値-hs、決済 Ask = mid+hs
        entry = o[i + 1] - hs
        res = 0.0
        for j in range(i + 1, i + max_hold + 1):
            if o[j] + hs >= entry + sl or h[j] + hs >= entry + sl:
                break
            if o[j] + hs <= entry - tp or l[j] + hs <= entry - tp:
                res = 1.0
                break
        short_lab[i] = res
    return pd.Series(long_lab, index=df.index), pd.Series(short_lab, index=df.index)


def build_external_features(index: pd.DatetimeIndex, externals: dict[str, pd.DataFrame],
                            intraday: bool) -> pd.DataFrame:
    """他市場 (米金利・VIX・ドル指数・株価指数など) の特徴量を FX の足に揃えて作る。

    未来データ混入を防ぐための時刻合わせ:
    - 1時間足: FX の足 T (T～T+1h) には、開始時刻が T 以前の他市場の足 (= T+1h までに確定済み) だけを使う
    - 日足: 各市場の「日付」と実際の終値時刻がずれるため、保守的に前日以前の値だけを使う
    """
    lags = (1, 6, 24) if intraday else (1, 5, 20)
    base = pd.DataFrame({"time": index.astype("datetime64[ns, UTC]")})
    out = pd.DataFrame(index=index)
    for name, ext in externals.items():
        c = ext["close"].astype(float)
        f = pd.DataFrame(index=ext.index)
        level_based = name in ("^TNX", "^VIX")   # 金利・VIX は水準とその変化が意味を持つ
        for n in lags:
            f[f"{name}_chg_{n}"] = c.diff(n) if level_based else np.log(c / c.shift(n))
        f[f"{name}_z100"] = (c - c.rolling(100).mean()) / c.rolling(100).std()
        f = f.replace([np.inf, -np.inf], np.nan)
        f["time"] = f.index.astype("datetime64[ns, UTC]")
        f = f.reset_index(drop=True).sort_values("time")
        merged = pd.merge_asof(base, f, on="time", direction="backward",
                               allow_exact_matches=intraday)
        for col in f.columns:
            if col != "time":
                out[col] = merged[col].to_numpy()
    return out
