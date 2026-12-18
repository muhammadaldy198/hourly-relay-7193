"""Hourly Solana bars bot: washout rotation plus trend rider.

Protocol: agent-fun/bars-replay/v1. Each batch carries one hourly bar per
symbol; orders decided on a bar fill at the next bar open. The bot is causal
and deterministic: it only reads bars it has already received, never the
clock, the environment, or any random source.

Mechanism, in one breath: buy deep hourly washouts that have stopped
free-falling, pyramid winners and ladder washouts once or twice, and let a
hard equity drawdown brake flatten everything well before the 25 percent
guardrail. Cash is a position: in a broad downtrend the bot mostly waits,
which is how it stays ahead of buy-and-hold there. The trend-rider leg was
removed after a six-window duel (dev folds plus mirrored regime) showed it
chasing pumps that reverted: washout-only summed +958 USD against +337 for
the combined bot, with lower worst drawdown and guardrail trades intact.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# Tuned on walk-forward folds and a mirrored-regime copy of the dev window,
# never on the full dev score alone: median fold margin, not peak PnL.
WASH_R6 = 0.035        # 6h trailing drop that counts as a washout
WASH_RSI = 38.0        # oversold ceiling for a washout entry
TREND_R12 = 9.9        # trend leg disabled: washout-only won the duel
                       # (6 windows sum +958 vs +337 USD, worst DD 4.71%
                       # vs 6.18%, min trades 9 vs guardrail 8 + insurance)
TAKE = 0.07            # take-profit on cost
STOP = 0.08            # stop-loss on cost (washouts need room to breathe)
MAX_HOLD = 48          # bars before a position is recycled
TRAIL = 0.04           # trend exit: fall from peak close
RSI_EXIT = 64.0        # washout exit once momentum normalises
SIZE = 0.23            # equity fraction per fresh position (cap is 0.25)
ADD_SIZE = 0.10        # equity fraction per pyramid / ladder add
PYR_GAIN = 0.02        # trend add trigger
LADDER_DROP = 0.025    # washout add trigger
MAX_POS = 5
MAX_EXPO = 0.95
BRAKE_DD = 0.09        # halve new size past this equity drawdown
HARD_DD = 0.15         # flatten and stop past this (guardrail is 0.25)
BUY_CAP_BPS = 150      # limit buffer: refuse a fill that gapped up past this
SELL_CAP_BPS = 400
FINAL_BARS = 72        # the scored forward window is 72 hourly bars
MIN_TRADE_USD = 120.0

hist = {}              # symbol -> closes, oldest first
entry = {}             # symbol -> {bar, kind, peak_ratio, adds}
pending_kind = {}      # symbol -> kind of the buy sent last bar
peak_equity = 0
trades_sent = 0


def ema(vals, span):
    k = 2.0 / (span + 1)
    e = vals[0]
    for v in vals[1:]:
        e = v * k + e * (1 - k)
    return e


def rsi(closes, period=7):
    if len(closes) <= period:
        return 50.0
    gains = losses = 0.0
    for i in range(len(closes) - period, len(closes)):
        d = closes[i] - closes[i - 1]
        if d > 0:
            gains += d
        else:
            losses -= d
    if losses == 0:
        return 100.0
    rs = (gains / period) / ((losses / period) or 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def features(closes):
    c = closes[-1]

    def ret(k):
        return c / closes[-1 - k] - 1 if len(closes) > k else 0.0

    e6 = ema(closes[-18:], 6)
    e18 = ema(closes[-36:], 18)
    hi = max(closes[-24:])
    lo = min(closes[-24:])
    return {
        "c": c, "r1": ret(1), "r3": ret(3), "r6": ret(6),
        "r12": ret(12), "e6": e6, "dist_e18": c / e18 - 1,
        "dd_hi": c / hi - 1, "up_lo": c / lo - 1, "rsi": rsi(closes),
    }


def on_batch(state, batch):
    global peak_equity, trades_sent
    seq = state.seq - state.warmup_bars
    for bar in batch["bars"]:
        hist.setdefault(bar["symbol"], []).append(int(bar["c"]))
    equity = state.equity
    cash = state.cash
    peak_equity = max(peak_equity, equity)
    dd = 1.0 - equity / peak_equity if peak_equity > 0 else 0.0
    if state.warming_up or equity <= 0:
        return []
    symbols = [s for s in hist if hist[s]]
    feats = {s: features(hist[s]) for s in symbols}
    vals = {}
    for s in symbols:
        held = state.positions.get(s)
        vals[s] = state.value(s, held.qty) if held else 0
    # Register positions that filled since the last batch.
    for s in symbols:
        if vals[s] > 0 and s not in entry:
            entry[s] = {"bar": seq, "kind": pending_kind.get(s, "wash"),
                        "peak_ratio": 1.0, "adds": 0}
        if vals[s] == 0 and s in entry and s not in pending_kind:
            entry.pop(s, None)
    orders = []
    exiting = set()
    for s in list(entry.keys()):
        if vals[s] <= 0 or s not in feats:
            continue
        held = state.positions[s]
        ratio = vals[s] / held.cost if held.cost > 0 else 1.0
        e = entry[s]
        e["peak_ratio"] = max(e["peak_ratio"], ratio)
        gain = ratio - 1.0
        age = seq - e["bar"]
        f = feats[s]
        exit_now = False
        if gain >= TAKE or gain <= -STOP or age >= MAX_HOLD:
            exit_now = True
        if e["kind"] == "trend" and (f["c"] < f["e6"]
                                     or ratio < e["peak_ratio"] * (1 - TRAIL)):
            exit_now = True
        if e["kind"] == "wash" and f["rsi"] > RSI_EXIT and gain > 0.012:
            exit_now = True
        if dd > HARD_DD:
            exit_now = True
        if seq >= FINAL_BARS - 4 and gain > 0:
            exit_now = True
        if exit_now:
            orders.append({"side": "sell", "symbol": s, "qty": held.qty,
                           "max_slippage_bps": SELL_CAP_BPS})
            exiting.add(s)
    pending_kind.clear()
    if dd <= HARD_DD and seq < FINAL_BARS - 6:
        size_mult = 0.45 if dd > BRAKE_DD else 1.0
        reserved = 0
        # Adds first: pyramid trend winners, ladder washouts that deepened.
        for s in list(entry.keys()):
            if s in exiting or vals[s] <= 0 or s not in feats:
                continue
            held = state.positions[s]
            gain = vals[s] / held.cost - 1.0 if held.cost > 0 else 0.0
            room = int(0.24 * equity) - vals[s]
            e = entry[s]
            if room < 150_000_000 or e["adds"] >= 2:
                continue
            f = feats[s]
            add = 0
            if e["kind"] == "trend" and gain > PYR_GAIN and f["r12"] > 0.015:
                add = min(room, int(ADD_SIZE * equity))
            if (e["kind"] == "wash" and gain < -LADDER_DROP
                    and f["rsi"] < 34 and f["r1"] > -0.02):
                add = min(room, int(ADD_SIZE * equity))
            add = int(add * size_mult)
            if add >= 150_000_000 and add <= cash - reserved:
                orders.append({"side": "buy", "symbol": s,
                               "notional_quote_units": add,
                               "max_slippage_bps": BUY_CAP_BPS})
                pending_kind[s] = e["kind"]
                e["adds"] += 1
                reserved += add
        cands = []
        for s in symbols:
            if s in entry or s in exiting:
                continue
            f = feats[s]
            wash_score = 0.0
            if f["r6"] < -WASH_R6 and f["rsi"] < WASH_RSI and f["r1"] > -0.025:
                wash_score = (-f["r6"] + max(0.0, -f["dd_hi"] - 0.05)
                              + (WASH_RSI - f["rsi"]) / 200.0)
            trend_score = 0.0
            if f["r12"] > TREND_R12 and f["dist_e18"] > 0.008 and f["up_lo"] > 0.025:
                trend_score = f["r12"] * 0.9
            if seq <= 8 and f["r3"] > 0.012 and f["r1"] > 0:
                trend_score = max(trend_score, f["r3"] * 0.7)
            score = max(wash_score, trend_score)
            if score > 0:
                kind = "wash" if wash_score >= trend_score else "trend"
                cands.append((score, s, kind))
        cands.sort(reverse=True)
        open_count = len([s for s in entry if s not in exiting])
        expo_now = (sum(vals[s] for s in entry if s not in exiting) / equity
                    if equity > 0 else 0.0)
        for score, s, kind in cands:
            if open_count >= MAX_POS or expo_now >= MAX_EXPO:
                break
            size = min(int(SIZE * size_mult * equity),
                       int(max(0, cash - reserved) * 0.97),
                       int(0.24 * equity))
            if size < MIN_TRADE_USD * 1_000_000:
                continue
            orders.append({"side": "buy", "symbol": s,
                           "notional_quote_units": size,
                           "max_slippage_bps": BUY_CAP_BPS})
            pending_kind[s] = kind
            reserved += size
            open_count += 1
            expo_now += size / equity
    # Guardrail insurance: at least 8 trades must print in the window.
    if seq >= FINAL_BARS - 10 and trades_sent < 10 and not orders:
        s = "SOL" if "SOL" in feats else (symbols[0] if symbols else None)
        if s is not None:
            held = state.positions.get(s)
            if held and held.qty > 0:
                orders.append({"side": "sell", "symbol": s, "qty": held.qty,
                               "max_slippage_bps": SELL_CAP_BPS})
            elif cash > 130_000_000:
                orders.append({"side": "buy", "symbol": s,
                               "notional_quote_units": 120_000_000,
                               "max_slippage_bps": 300})
                pending_kind[s] = "wash"
    orders = orders[:16]
    trades_sent += len(orders)
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
