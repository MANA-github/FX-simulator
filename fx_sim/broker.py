"""仮想ブローカー。実際の発注は一切行わず、口座残高とポジションを計算上で管理するだけ。

価格は Yahoo Finance の仲値(mid)とみなし、スプレッドの半分ずつを売買時に不利に加算する。
損益は「クォート通貨 = 円」の通貨ペア (USD/JPY, EUR/JPY など) を前提に円で計算する。

証拠金の考え方 (国内 FX の個人口座を想定):
- 必要証拠金 = 取引数量 × 約定価格 ÷ max_leverage (国内の個人は最大 25 倍)
- 証拠金維持率 = 有効証拠金 ÷ 必要証拠金 × 100。losscut_level_pct を下回ると強制ロスカット
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class Position:
    side: int                 # +1 = 買い(ロング), -1 = 売り(ショート)
    units: int
    entry_time: object
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_bar: int
    ai_prob_up: float
    margin_jpy: float = 0.0       # 必要証拠金
    losscut_price: float = 0.0    # 証拠金維持率がロスカット水準に達する価格


@dataclass
class Trade:
    trade_id: int
    side: str
    units: int
    entry_time: str
    entry_price: float
    exit_time: str
    exit_price: float
    exit_reason: str
    hold_bars: int
    pips: float
    pnl_jpy: float
    balance_after_jpy: float
    ai_prob_up_at_entry: float
    sl_pips: float = 0.0       # このトレードの損切り幅
    tp_pips: float = 0.0       # このトレードの利確幅

    def to_dict(self):
        return asdict(self)


@dataclass
class VirtualBroker:
    initial_balance: float
    pip_size: float
    spread_pips: float
    max_leverage: float = 25.0
    losscut_level_pct: float = 100.0
    balance: float = 0.0
    position: Position | None = None
    trades: list[Trade] = field(default_factory=list)

    def __post_init__(self):
        self.balance = self.initial_balance
        self.half_spread = self.spread_pips * self.pip_size / 2

    # ---- 約定価格 (スプレッド込み) ----
    def _entry_price(self, side: int, mid: float) -> float:
        return mid + side * self.half_spread

    def _exit_price(self, side: int, mid: float) -> float:
        return mid - side * self.half_spread

    def required_margin(self, units: int, price: float) -> float:
        return units * price / self.max_leverage

    def open(self, side: int, units: int, mid: float, time, bar: int,
             sl_pips: float, tp_pips: float, prob: float) -> Position:
        assert self.position is None
        px = self._entry_price(side, mid)
        margin = self.required_margin(units, px)
        # 有効証拠金 = balance + (P - px)*side*units が margin * losscut% に達する価格 P
        losscut = px + side * (margin * self.losscut_level_pct / 100 - self.balance) / units
        self.position = Position(
            side=side, units=units, entry_time=time, entry_price=px,
            stop_loss=px - side * sl_pips * self.pip_size,
            take_profit=px + side * tp_pips * self.pip_size,
            entry_bar=bar, ai_prob_up=prob, margin_jpy=margin, losscut_price=losscut)
        return self.position

    def close(self, exit_price: float, time, bar: int, reason: str) -> Trade:
        p = self.position
        assert p is not None
        diff = (exit_price - p.entry_price) * p.side
        pnl = diff * p.units
        self.balance += pnl
        tr = Trade(
            trade_id=len(self.trades) + 1, side="BUY" if p.side > 0 else "SELL",
            units=p.units, entry_time=str(p.entry_time), entry_price=round(p.entry_price, 5),
            exit_time=str(time), exit_price=round(exit_price, 5), exit_reason=reason,
            hold_bars=bar - p.entry_bar, pips=round(diff / self.pip_size, 1),
            pnl_jpy=round(pnl, 0), balance_after_jpy=round(self.balance, 0),
            ai_prob_up_at_entry=round(p.ai_prob_up, 4),
            sl_pips=round(abs(p.entry_price - p.stop_loss) / self.pip_size, 1),
            tp_pips=round(abs(p.take_profit - p.entry_price) / self.pip_size, 1))
        self.trades.append(tr)
        self.position = None
        return tr

    def close_at_mid(self, mid: float, time, bar: int, reason: str) -> Trade:
        return self.close(self._exit_price(self.position.side, mid), time, bar, reason)

    def check_stops(self, o: float, h: float, l: float, time, bar: int) -> Trade | None:
        """足の高値・安値で損切り/利確に触れたか判定。両方触れた足は保守的に損切り扱い。"""
        p = self.position
        if p is None:
            return None
        # 決済側の価格 (買いなら Bid = mid - half, 売りなら Ask = mid + half)
        eo, eh, el = (self._exit_price(p.side, x) for x in (o, h, l))
        # 損切りラインと強制ロスカットラインのうち、先に触れる方を採用
        if p.side > 0:
            lc_first = p.losscut_price >= p.stop_loss
            stop = p.losscut_price if lc_first else p.stop_loss
        else:
            lc_first = p.losscut_price <= p.stop_loss
            stop = p.losscut_price if lc_first else p.stop_loss
        sl_name = "LOSSCUT" if lc_first else "STOP_LOSS"
        if p.side > 0:
            if eo <= stop:      # 窓開けで損切り(ロスカット)ラインを越えた
                return self.close(eo, time, bar, f"{sl_name}(gap)")
            if el <= stop:
                return self.close(stop, time, bar, sl_name)
            if eo >= p.take_profit:
                return self.close(eo, time, bar, "TAKE_PROFIT(gap)")
            if eh >= p.take_profit:
                return self.close(p.take_profit, time, bar, "TAKE_PROFIT")
        else:
            if eo >= stop:
                return self.close(eo, time, bar, f"{sl_name}(gap)")
            if eh >= stop:
                return self.close(stop, time, bar, sl_name)
            if eo <= p.take_profit:
                return self.close(eo, time, bar, "TAKE_PROFIT(gap)")
            if el <= p.take_profit:
                return self.close(p.take_profit, time, bar, "TAKE_PROFIT")
        return None

    def equity(self, mid: float) -> float:
        p = self.position
        if p is None:
            return self.balance
        return self.balance + (self._exit_price(p.side, mid) - p.entry_price) * p.side * p.units
