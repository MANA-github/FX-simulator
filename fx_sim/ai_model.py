"""売買判断 AI (機械学習: 勾配ブースティング)。

ウォークフォワード方式: 一定本数ごとに「その時点までに結果が確定したデータだけ」で再学習し、
未来のデータを一切見ずに次の判断を出す (先読みバイアス防止)。

他の通貨ペアのデータ (add_pool) も学習に混ぜられる。混ぜるのは「その時点で結果が確定済み」の行だけ。

予測対象 (labels) は複数持てる:
- 方向モード: {"up": 4本後に上がるか}
- バリアモード: {"long": 買えば利確に先に届くか, "short": 売れば利確に先に届くか}
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


class TradingAI:
    def __init__(self, features: pd.DataFrame, labels: dict[str, pd.Series], horizon: int,
                 train_window: int, min_train: int, seed: int = 42,
                 optional_cols: list[str] | None = None):
        """horizon: ラベルが確定するまでの最大本数。
        optional_cols: 欠損を許す列 (他市場データ。休場中や取得開始前は NaN になる)。
        HistGradientBoosting は欠損値をそのまま扱える。それ以外の列が欠損した行は使わない。"""
        self.X = features.to_numpy(dtype=float)
        self.labels = {k: v.to_numpy(dtype=float) for k, v in labels.items()}
        optional = set(optional_cols or [])
        req = [i for i, col in enumerate(features.columns) if col not in optional]
        self.row_ok = ~np.isnan(self.X[:, req]).any(axis=1)
        self.horizon = horizon
        self.train_window = train_window
        self.min_train = min_train
        self.seed = seed
        self.models: dict[str, HistGradientBoostingClassifier] = {}
        self.train_count = 0
        self.optional = optional
        self.columns = list(features.columns)
        self.times = (features.index.as_unit("ns").asi8
                      if isinstance(features.index, pd.DatetimeIndex) else None)
        self.pools: list[dict] = []
        self.last_train_rows = 0

    def add_pool(self, features: pd.DataFrame, labels: dict[str, pd.Series], horizon: int):
        """他の通貨ペアの特徴量とラベルを学習用に追加する (予測・売買はしない)。

        行 i のラベルは、そのペアの足 i+horizon の終値で確定する。学習時刻 T には、
        確定した足の開始時刻 <= T の行だけを使う (= T の足の終値時点で結果が分かっている)。
        """
        assert list(features.columns) == self.columns, "特徴量の列が売買対象ペアと一致しません"
        assert self.times is not None
        X = features.to_numpy(dtype=float)
        req = [i for i, col in enumerate(self.columns) if col not in self.optional]
        times = features.index.as_unit("ns").asi8
        res = np.full(len(times), np.iinfo(np.int64).max)  # 確定しない行は使わない
        if len(times) > horizon:
            res[:len(times) - horizon] = times[horizon:]
        self.pools.append({"X": X, "row_ok": ~np.isnan(X[:, req]).any(axis=1),
                           "labels": {k: labels[k].to_numpy(dtype=float) for k in self.labels},
                           "time": times, "resolved": res})

    def retrain(self, t: int) -> bool:
        """足 t の終値時点で再学習する。ラベルが確定している t-horizon までのデータのみ使用。"""
        end = t - self.horizon + 1  # 行 end-1 のラベルは足 t の終値で確定済み
        if end < self.min_train:    # 負のインデックスで未来データを掴まないよう必ず弾く
            return False
        start = max(0, end - self.train_window)
        new_models = {}
        for name, lab in self.labels.items():
            y = lab[start:end]
            ok = self.row_ok[start:end] & ~np.isnan(y)
            X, y = self.X[start:end][ok], y[ok]
            if len(y) < self.min_train or len(np.unique(y)) < 2:
                return False
            if self.pools:
                # 他ペアは「売買対象ペアの学習期間と同じ時間帯」かつ「足 t の時点で確定済み」の行だけ
                win_start, now = self.times[start], self.times[t]
                Xs, ys = [X], [y]
                for pool in self.pools:
                    py = pool["labels"][name]
                    m = ((pool["time"] >= win_start) & (pool["resolved"] <= now)
                         & pool["row_ok"] & ~np.isnan(py))
                    Xs.append(pool["X"][m])
                    ys.append(py[m])
                X, y = np.concatenate(Xs), np.concatenate(ys)
            self.last_train_rows = len(y)
            # 他市場データの取得開始前など、学習期間中ずっと欠損している列は定数 0 にする
            # (定数列は分岐に使われないので、その列は実質的に無視される)
            all_nan = np.isnan(X).all(axis=0)
            if all_nan.any():
                X = X.copy()
                X[:, all_nan] = 0.0
            m = HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=50,
                l2_regularization=1.0, early_stopping=False, random_state=self.seed)
            m.fit(X, y)
            new_models[name] = m
        self.models = new_models
        self.train_count += 1
        return True

    def predict(self, t: int) -> dict[str, float] | None:
        if not self.models or not self.row_ok[t]:
            return None
        x = self.X[t:t + 1]
        return {name: float(m.predict_proba(x)[0, 1]) for name, m in self.models.items()}
