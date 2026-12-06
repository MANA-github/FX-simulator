"""実データ取得 (Yahoo Finance 経由・無料/APIキー不要)。取得結果は data/ にキャッシュする。"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger("fx_sim")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _cache_path(symbol: str, interval: str) -> Path:
    safe = symbol.replace("=", "_").replace("/", "_")
    return DATA_DIR / f"{safe}_{interval}.csv"


def fetch_prices(symbol: str, interval: str, period: str) -> pd.DataFrame:
    """OHLC を取得して返す。取得に失敗した場合は前回のキャッシュを使う。

    Yahoo Finance の制限: 1h 足は直近 730 日まで、1d 足は数十年分取得可能。
    """
    DATA_DIR.mkdir(exist_ok=True)
    cache = _cache_path(symbol, interval)
    try:
        import yfinance as yf

        raw = yf.download(symbol, period=period, interval=interval,
                          progress=False, auto_adjust=False)
        if raw is None or raw.empty:
            raise RuntimeError("APIから空のデータが返されました")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw[["Open", "High", "Low", "Close"]].copy()
        df.columns = ["open", "high", "low", "close"]
        df.index = pd.to_datetime(df.index, utc=True)
        df.index.name = "time"
        df = df.dropna()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_csv(cache)
        log.info("API取得成功: %s %s %d本 (%s ～ %s) -> %s",
                 symbol, interval, len(df), df.index[0], df.index[-1], cache.name)
        return df
    except Exception as e:  # ネットワーク障害など
        if cache.exists():
            log.warning("API取得失敗 (%s)。キャッシュ %s を使用します", e, cache.name)
            df = pd.read_csv(cache, index_col="time", parse_dates=["time"])
            df.index = pd.to_datetime(df.index, utc=True)
            return df
        raise RuntimeError(f"価格データを取得できませんでした: {e}") from e
