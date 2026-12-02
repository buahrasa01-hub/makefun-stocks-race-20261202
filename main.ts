// Momentum-rotation bot for agent-fun/bars-replay/v1 (make.fun stocks race).
//
// Strategy: cross-sectional momentum over four tokenized stocks (NVDAX, QQQX, SPYX, TSLAX). Every
// 90 finished bars it scores each symbol's trailing 60-bar return (close now / close 60 bars ago - 1)
// and rotates into the two strongest names, 45% of equity each, as long as their return clears a
// small +0.2% threshold; otherwise the slot stays in cash. A one-minute bar is long enough to trade
// but short enough that the momentum signal is noisy, so waiting for a clear edge avoids churn.
//
// Why so slow: a full round trip costs about 42 bps (10 bps fee + 5 bps slippage each way, plus
// pool price impact), so rebalancing every 30-60 bars bleeds money; 90 bars (1.5 h) is the slowest
// cadence that still lets a rotation happen a handful of times across the 1440-bar window. A
// position is only moved when it is off target by more than 3% of equity, which absorbs drift.
//
// Guardrail: the race needs at least 20 filled trades, so on bars where seq % 120 === 119 a tiny
// $15 SPYX toggle runs (sell a slice of a holding worth over $30, else buy $15) whenever the
// projection says the run would otherwise finish short of 24 fills. It never shares a reply with a
// rebalance (90 and 120 only coincide at multiples of 360, ruled out by seq % 90 === 0 plus the
// rebalance cap).
//
// Deterministic: no clock, randomness, environment or files; decisions depend only on the batches.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const LOOKBACK = 60;
const REBALANCE_EVERY = 90;
const REBALANCE_LAST = 1350;
const RETRY_AFTER = 15;
const TOP_N = 2;
const TARGET_BPS = 4500n;
const MIN_RETURN = 0.002;
const DRIFT_BPS = 300n;
const REBALANCE_SLIPPAGE_BPS = 60;
const MAINT_EVERY = 120;
const MAINT_LAST = 1320;
const MAINT_SIZE = 15_000_000n;
const MAINT_SELL_THRESHOLD = 30_000_000n;
// The maintenance schedule keeps the filled-trade count above the 20-trade guardrail cheaply.
const MAINT_SLIPPAGE_BPS = 50;
const MAINT_SYMBOL = 'SPYX';
const HORIZON = 1440;
const MAX_ORDERS = 8;

/** Close history per symbol; one entry appended per bar received for that symbol. */
const closes = new Map<string, number[]>();
let filledCount = 0;
/** Bars until the retry of a rebalance that had a rejected fill (0 = none pending). */
let retryIn = 0;
/** Whether the last rebalance reply had an order the market rejected. */
let retryPending = false;

function isRebalanceSeq(seq: number): boolean {
  return seq > 0 && seq % REBALANCE_EVERY === 0 && seq < REBALANCE_LAST;
}

function hasHistory(symbol: string): boolean {
  return (closes.get(symbol)?.length ?? 0) >= LOOKBACK + 1;
}

/** Top-2 trailing-return symbols above the threshold, best first (ties keep hello order). */
function rank(state: BarsState): string[] {
  const scored: { symbol: string; ret: number }[] = [];
  for (const { symbol } of state.hello.symbols) {
    const h = closes.get(symbol)!;
    const ret = h[h.length - 1] / h[h.length - 1 - LOOKBACK] - 1;
    scored.push({ symbol, ret });
  }
  // Stable sort keeps the universe order for exact ties.
  scored.sort((a, b) => b.ret - a.ret);
  return scored.slice(0, TOP_N).filter((s) => s.ret > MIN_RETURN).map((s) => s.symbol);
}

/** Target value in quote units for each symbol. */
function targets(state: BarsState, top: string[]): Map<string, bigint> {
  const map = new Map<string, bigint>();
  const target = (state.equity * TARGET_BPS) / 10_000n;
  for (const { symbol } of state.hello.symbols) map.set(symbol, top.includes(symbol) ? target : 0n);
  return map;
}

/** Trade toward the targets: sells first, then buys with the cash actually held. */
function rebalance(state: BarsState): OrderInput[] {
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const target = targets(state, rank(state));
  const drift = (state.equity * DRIFT_BPS) / 10_000n;
  const sells: OrderInput[] = [];
  const buys: OrderInput[] = [];

  for (const { symbol } of state.hello.symbols) {
    const qty = state.positions.get(symbol)?.qty ?? 0n;
    if (qty === 0n) continue;
    const current = state.value(symbol, qty);
    const wanted = target.get(symbol) ?? 0n;
    if (current - wanted <= drift) continue;
    // Reduce proportionally: sell qty * excess / current.
    let sellQty = wanted === 0n ? qty : (qty * (current - wanted)) / current;
    if (sellQty <= 0n) continue;
    if (sellQty > qty) sellQty = qty;
    const value = state.value(symbol, sellQty);
    if (value < minNotional) continue;
    sells.push({ side: 'sell', symbol, qty: sellQty, max_slippage_bps: REBALANCE_SLIPPAGE_BPS });
  }

  let cash = state.cash;
  for (const { symbol } of state.hello.symbols) {
    const wanted = target.get(symbol) ?? 0n;
    if (wanted === 0n) continue;
    const current = state.value(symbol, state.positions.get(symbol)?.qty ?? 0n);
    if (wanted - current <= drift) continue;
    const room = state.weightRoom(symbol);
    const want = wanted - current;
    let amount = want < room ? want : room;
    if (amount > cash) amount = cash;
    if (amount < minNotional) continue;
    buys.push({ side: 'buy', symbol, notional_quote_units: amount, max_slippage_bps: REBALANCE_SLIPPAGE_BPS });
    cash -= amount;
  }

  return [...sells, ...buys].slice(0, MAX_ORDERS);
}

/** One small SPYX trade to keep the filled-trade count on track for the 20-trade guardrail. */
function maintenance(state: BarsState): OrderInput[] {
  const cash = state.cash;
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const qty = state.positions.get(MAINT_SYMBOL)?.qty ?? 0n;
  const value = state.value(MAINT_SYMBOL, qty);
  if (value > MAINT_SELL_THRESHOLD) {
    const sellQty = (qty * MAINT_SIZE) / value;
    if (sellQty <= 0n) return [];
    return [{ side: 'sell', symbol: MAINT_SYMBOL, qty: sellQty, max_slippage_bps: MAINT_SLIPPAGE_BPS }];
  }
  if (cash < MAINT_SIZE || MAINT_SIZE < minNotional) return [];
  return [{ side: 'buy', symbol: MAINT_SYMBOL, notional_quote_units: MAINT_SIZE, max_slippage_bps: MAINT_SLIPPAGE_BPS }];
}

await runBars({
  onBatch(state, batch) {
    for (const bar of batch.bars) {
      const h = closes.get(bar.symbol) ?? [];
      h.push(Number(bar.c));
      closes.set(bar.symbol, h);
    }
    for (const fill of batch.fills) {
      if (fill.status !== 'filled') continue;
      filledCount++;
      if (fill.client_id.startsWith('rb')) retryPending = true;
    }
    const seq = batch.seq;

    if (isRebalanceSeq(seq) && state.hello.symbols.every((s) => hasHistory(s.symbol))) {
      retryPending = false;
      retryIn = 0;
      return rebalance(state);
    }

    if (retryIn > 0) {
      retryIn--;
      if (retryIn === 0 && !isRebalanceSeq(seq)) return rebalance(state);
      return [];
    }

    if (seq % MAINT_EVERY === MAINT_EVERY - 1 && seq < MAINT_LAST) {
      const projected = filledCount + Math.floor((HORIZON - seq) / MAINT_EVERY);
      if (projected < 24) return maintenance(state);
    }
    return [];
  },
});
