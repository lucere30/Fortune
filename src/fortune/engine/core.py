"""Numba simulation kernels.

``simulate_shares`` – exact share/cash accounting: target weights decided at bar ``s`` are filled at
bar ``s + delay`` at the open (or close), with commissions (bps / per share / minimum), fixed
slippage, square-root impact, participation caps, lot rounding, short permission, borrow / cash /
margin financing and delisting liquidation. Positions are marked to market at each bar close.

``simulate_weights`` – fast return-space approximation (drifting weights, proportional costs) for
very large parameter sweeps.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def simulate_shares(target, rebalance, exec_px, close, volume, sigma, last_valid,
                    init_cash, delay, comm_bps, comm_ps, min_comm, slip_bps, impact_coef,
                    max_part, threshold, min_trade_value, fractional, lot, allow_short,
                    borrow_bar, cash_rate_bar, margin_rate_bar, close_on_delist,
                    record_pos, record_trades, max_trades,
                    use_limits, no_buy, no_sell, t_plus_one, day_id, sell_tax, both_fee):
    """Market-rule arguments (A-shares):
    use_limits / no_buy / no_sell : (T, N) flags at the fill bar (limit-up, limit-down, suspended)
    t_plus_one / day_id           : shares bought in a session cannot be sold in the same session
    sell_tax / both_fee           : (T,) fractions of notional (stamp duty on sells, transfer fee both ways)
    """
    T, N = close.shape
    shares = np.zeros(N)
    bought_today = np.zeros(N)
    last_px = np.full(N, np.nan)
    equity = np.empty(T)
    cash_out = np.empty(T)
    gross = np.empty(T)
    net = np.empty(T)
    turnover = np.zeros(T)
    costs = np.zeros(T)
    pos_out = np.zeros((T if record_pos else 1, N))
    cap = max_trades if record_trades else 1
    tr_t = np.empty(cap, dtype=np.int64)
    tr_a = np.empty(cap, dtype=np.int64)
    tr_q = np.empty(cap)
    tr_p = np.empty(cap)
    tr_c = np.empty(cap)
    ntr = 0
    overflow = False
    cash = init_cash
    bankrupt = False
    ref = np.empty(N)

    for t in range(T):
        if t_plus_one and (t == 0 or day_id[t] != day_id[t - 1]):
            for i in range(N):
                bought_today[i] = 0.0
        # ---------------------------------------------------------------- financing (held from t-1 to t)
        if t > 0:
            sv = 0.0
            for i in range(N):
                if shares[i] < 0 and last_px[i] == last_px[i]:
                    sv -= shares[i] * last_px[i]
            fin = -sv * borrow_bar
            if cash > 0:
                fin += cash * cash_rate_bar
            else:
                fin += cash * margin_rate_bar
            cash += fin
            costs[t] -= fin if fin < 0 else 0.0

        traded = 0.0
        # ---------------------------------------------------------------- execution
        s = t - delay
        if s >= 0 and rebalance[s] and not bankrupt:
            eq = cash
            for i in range(N):
                p = exec_px[t, i]
                if not (p == p and p > 0):
                    p = last_px[i]
                ref[i] = p
                if shares[i] != 0.0 and p == p:
                    eq += shares[i] * p
            if eq > 0:
                for i in range(N):
                    p = exec_px[t, i]
                    if not (p == p and p > 0):
                        continue  # not tradable at this bar (not listed / halted)
                    w = target[s, i]
                    if w != w:
                        w = 0.0
                    if not allow_short and w < 0:
                        w = 0.0
                    cur_w = shares[i] * p / eq
                    # threshold only filters *resizing*; opening from flat and closing to flat always trade
                    if abs(w - cur_w) < threshold and w != 0.0 and shares[i] != 0.0:
                        continue
                    desired = w * eq / p
                    if not fractional:
                        desired = np.trunc(desired / lot) * lot
                    d = desired - shares[i]
                    if use_limits and ((d > 0 and no_buy[t, i]) or (d < 0 and no_sell[t, i])):
                        continue  # limit-up (cannot buy) / limit-down (cannot sell) / suspended
                    if t_plus_one and d < 0 and shares[i] > 0:
                        sellable = shares[i] - bought_today[i]
                        if sellable <= 0:
                            continue
                        if -d > sellable:
                            d = -sellable
                    if max_part > 0 and t > 0:
                        v = volume[t - 1, i]
                        if v == v:
                            capq = max_part * v
                            if abs(d) > capq:
                                d = capq if d > 0 else -capq
                    if not fractional and d != 0.0:
                        # order size in whole lots; odd lots may only be sold as a full exit
                        if d > 0 or shares[i] + d != 0.0:
                            d = np.trunc(d / lot) * lot
                    if d == 0.0 or abs(d) * p < min_trade_value or abs(d) * p < 1e-9 * eq:
                        continue  # (the 1e-9*equity floor drops floating-point dust trades)
                    slip = slip_bps * 1e-4
                    if impact_coef > 0 and t > 0:
                        v = volume[t - 1, i]
                        sg = sigma[t - 1, i]
                        if v == v and v > 0 and sg == sg:
                            slip += impact_coef * sg * np.sqrt(abs(d) / v)
                    fill = p * (1.0 + slip) if d > 0 else p * (1.0 - slip)
                    notional = abs(d) * fill
                    comm = notional * comm_bps * 1e-4 + abs(d) * comm_ps
                    if comm < min_comm:
                        comm = min_comm
                    comm += notional * both_fee[t]
                    if d < 0:
                        comm += notional * sell_tax[t]
                    cash -= d * fill + comm
                    shares[i] += d
                    if abs(shares[i]) < 1e-12:
                        shares[i] = 0.0
                    if t_plus_one and d > 0:
                        bought_today[i] += d
                    traded += notional
                    costs[t] += comm + abs(d) * abs(fill - p)
                    if record_trades:
                        if ntr < cap:
                            tr_t[ntr] = t
                            tr_a[ntr] = i
                            tr_q[ntr] = d
                            tr_p[ntr] = fill
                            tr_c[ntr] = comm
                            ntr += 1
                        else:
                            overflow = True

        # ---------------------------------------------------------------- delisting liquidation
        if close_on_delist:
            for i in range(N):
                if shares[i] != 0.0 and last_valid[i] == t:
                    c = close[t, i]
                    if c == c and c > 0:
                        d = -shares[i]
                        slip = slip_bps * 1e-4
                        fill = c * (1.0 + slip) if d > 0 else c * (1.0 - slip)
                        comm = abs(d) * fill * comm_bps * 1e-4 + abs(d) * comm_ps
                        if comm < min_comm:
                            comm = min_comm
                        comm += abs(d) * fill * both_fee[t]
                        if d < 0:
                            comm += abs(d) * fill * sell_tax[t]
                        cash -= d * fill + comm
                        shares[i] = 0.0
                        traded += abs(d) * fill
                        costs[t] += comm + abs(d) * abs(fill - c)
                        if record_trades:
                            if ntr < cap:
                                tr_t[ntr] = t
                                tr_a[ntr] = i
                                tr_q[ntr] = d
                                tr_p[ntr] = fill
                                tr_c[ntr] = comm
                                ntr += 1
                            else:
                                overflow = True

        # ---------------------------------------------------------------- mark to market at close
        val = 0.0
        g = 0.0
        for i in range(N):
            c = close[t, i]
            if c == c and c > 0:
                last_px[i] = c
            if shares[i] != 0.0 and last_px[i] == last_px[i]:
                x = shares[i] * last_px[i]
                val += x
                g += abs(x)
        e = cash + val
        equity[t] = e
        cash_out[t] = cash
        if e > 0:
            gross[t] = g / e
            net[t] = val / e
            turnover[t] = traded / e
        else:
            gross[t] = np.nan
            net[t] = np.nan
            turnover[t] = np.nan
            bankrupt = True
        if record_pos:
            for i in range(N):
                pos_out[t, i] = shares[i]

    return (equity, cash_out, gross, net, turnover, costs, pos_out,
            tr_t[:ntr], tr_a[:ntr], tr_q[:ntr], tr_p[:ntr], tr_c[:ntr], overflow)


@njit(cache=True, nogil=True)
def simulate_weights(target, rebalance, open_, close, delay, at_open, cost_rate, allow_short, borrow_bar):
    """Return-space simulation. Weights drift with prices between rebalances; trading cost =
    cost_rate * |delta w|. Returns (returns, gross, net, turnover)."""
    T, N = close.shape
    w = np.zeros(N)
    ret = np.zeros(T)
    gross = np.zeros(T)
    net = np.zeros(T)
    turn = np.zeros(T)
    for t in range(T):
        s = t - delay
        trade = s >= 0 and rebalance[s]
        r_tot = 1.0
        if t > 0:
            # leg 1: previous close -> execution point (open) with old weights, if trading at open
            if trade and at_open:
                pr = 0.0
                for i in range(N):
                    a = close[t - 1, i]
                    b = open_[t, i]
                    if w[i] != 0.0 and a == a and b == b and a > 0:
                        pr += w[i] * (b / a - 1.0)
                r_tot *= 1.0 + pr
                _drift(w, close[t - 1], open_[t], pr)
            elif not trade:
                pr = 0.0
                for i in range(N):
                    a = close[t - 1, i]
                    b = close[t, i]
                    if w[i] != 0.0 and a == a and b == b and a > 0:
                        pr += w[i] * (b / a - 1.0)
                r_tot *= 1.0 + pr
                _drift(w, close[t - 1], close[t], pr)
            elif not at_open:
                # trade at close: old weights earn the whole bar first
                pr = 0.0
                for i in range(N):
                    a = close[t - 1, i]
                    b = close[t, i]
                    if w[i] != 0.0 and a == a and b == b and a > 0:
                        pr += w[i] * (b / a - 1.0)
                r_tot *= 1.0 + pr
                _drift(w, close[t - 1], close[t], pr)
        if trade:
            tw = 0.0
            for i in range(N):
                x = target[s, i]
                if x != x:
                    x = 0.0
                if not allow_short and x < 0:
                    x = 0.0
                px = open_[t, i] if at_open else close[t, i]
                if not (px == px and px > 0):
                    x = w[i]  # untradable: keep
                tw += abs(x - w[i])
                w[i] = x
            r_tot *= 1.0 - cost_rate * tw
            turn[t] = tw
            if at_open:
                pr = 0.0
                for i in range(N):
                    a = open_[t, i]
                    b = close[t, i]
                    if w[i] != 0.0 and a == a and b == b and a > 0:
                        pr += w[i] * (b / a - 1.0)
                r_tot *= 1.0 + pr
                _drift(w, open_[t], close[t], pr)
        sv = 0.0
        g = 0.0
        n_ = 0.0
        for i in range(N):
            g += abs(w[i])
            n_ += w[i]
            if w[i] < 0:
                sv -= w[i]
        r_tot *= 1.0 - sv * borrow_bar
        ret[t] = r_tot - 1.0
        gross[t] = g
        net[t] = n_
    return ret, gross, net, turn


@njit(cache=True, nogil=True)
def _drift(w, a, b, port_ret):
    denom = 1.0 + port_ret
    if denom <= 0:
        return
    for i in range(w.shape[0]):
        if w[i] != 0.0 and a[i] == a[i] and b[i] == b[i] and a[i] > 0:
            w[i] = w[i] * (b[i] / a[i]) / denom
        elif w[i] != 0.0:
            w[i] = w[i] / denom
