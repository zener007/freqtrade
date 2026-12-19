"""Offline synthetic records for the Deribit wallet, persistence and real-bot tests."""

from copy import deepcopy
from datetime import UTC, datetime

import ccxt

from freqtrade.enums import CandleType, MarginMode, RunMode, TradingMode
from freqtrade.persistence import Order, Trade


BTC_PERP = "BTC/USDC:USDC"
BTC_SPOT = "BTC/USDT"
PRICE = 60_000
EPOCH = 1735689600000


def simulation_config(template, pair, *, timeframe="5m", entry="limit", exit_="limit"):
    config = deepcopy(template)
    swap = ":" in pair
    currency = pair.split("/")[1].split(":")[0]
    for key in ("fiat_display_currency", "api_server", "telegram", "external_message_consumer"):
        config.pop(key, None)
    config.update(
        exchange={
            "name": "deribit",
            "enable_ws": False,
            "pair_whitelist": [pair],
            "pair_blacklist": [],
        },
        dry_run=True,
        runmode=RunMode.DRY_RUN,
        dry_run_wallet=1000,
        stake_amount=60.0,
        stake_currency=currency,
        timeframe=timeframe,
        db_url="sqlite://",
        trading_mode=TradingMode.FUTURES if swap else TradingMode.SPOT,
        candle_type_def=CandleType.FUTURES if swap else CandleType.SPOT,
        margin_mode=MarginMode.ISOLATED if swap else MarginMode.NONE,
        order_types={
            "entry": entry,
            "exit": exit_,
            "stoploss": "market",
            "stoploss_on_exchange": False,
        },
        order_time_in_force={"entry": "GTC", "exit": "GTC"},
        entry_pricing={"price_side": "other", "use_order_book": True, "order_book_top": 1},
        exit_pricing={"price_side": "other", "use_order_book": True, "order_book_top": 1},
        minimal_roi={"0": 10.0},
        stoploss=-0.2,
        trailing_stop=False,
        amount_reserve_percent=0,
        tradable_balance_ratio=1,
        initial_state="running",
        force_entry_enable=True,
        strategy="StrategyTestV3Futures" if swap else "StrategyTestV3",
    )
    return config


def make_trade(exchange, pair, *, short=False, leverage=1):
    """Construct a trade using the units received from the concrete adapter."""
    return Trade(
        pair=pair,
        base_currency=exchange.get_pair_base_currency(pair),
        stake_currency=exchange.get_pair_quote_currency(pair),
        stake_amount=60 / leverage,
        amount=0,
        amount_requested=0.001,
        is_open=True,
        open_date=datetime(2025, 1, 1, tzinfo=UTC),
        open_rate=PRICE,
        fee_open=0,
        fee_close=0,
        leverage=leverage,
        exchange=exchange.id,
        is_short=short,
        trading_mode=exchange.trading_mode,
        timeframe=5,
        contract_size=exchange.get_contract_size(pair),
        amount_precision=exchange.get_precision_amount(pair),
        price_precision=0.1,
        precision_mode=exchange.precisionMode,
        precision_mode_price=exchange.precision_mode_price,
    )


def order_record(
    exchange,
    trade,
    *,
    side,
    quantity,
    order_id,
    filled=None,
    base_fee=0.0,
    price=PRICE,
    state="filled",
):
    """Raw coin-denominated Deribit order -> actual CCXT parser -> ORM record."""
    qty = float(quantity)
    raw = {
        "order_id": order_id,
        "instrument_name": exchange.markets[trade.pair]["id"],
        "direction": side,
        "order_type": "limit",
        "order_state": state,
        "amount": qty,
        "filled_amount": qty if filled is None else float(filled),
        "price": price,
        "average_price": price,
        "commission": base_fee,
        "creation_timestamp": EPOCH,
        "last_update_timestamp": EPOCH + 1000,
    }
    order = exchange._order_contracts_to_amount(exchange._api.parse_order(raw))
    record = Order.parse_from_ccxt_object(order, trade.pair, side)
    # This is a wallet/ORM test. Fee detection from exchange executions is tested by the bot.
    record.ft_fee_base = base_fee
    return record


class LocalBook:
    """Synthetic, one-tick spread. No volume is shared between independent cases."""

    def __init__(self, pair):
        self.pair = pair
        self.bid, self.ask = PRICE - 0.1, PRICE

    def set_side(self, side, *, price=PRICE, resting=False):
        # For a limit order "same" side pricing uses the best bid/ask.
        buying_at_price = (side == "buy") != resting
        self.bid, self.ask = (price - 0.1, price) if buying_at_price else (price, price + 0.1)

    def snapshot(self, pair, limit=None):
        assert pair == self.pair
        return {"symbol": pair, "bids": [[self.bid, 20.0]], "asks": [[self.ask, 20.0]]}


def create_bot_case(
    template,
    pair,
    monkeypatch,
    *,
    timeframe="5m",
    entry="limit",
    exit_="limit",
    leverage=1,
    fee=0.0,
    funding_rate=0.0,
    step=0.0001,
    config_update=None,
):
    """Return a context that supplies a fully initialized, bounded, offline dry-run bot."""
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    import pandas as pd

    from freqtrade.freqtradebot import FreqtradeBot
    from freqtrade.resolvers import ExchangeResolver
    from tests.deribit_helpers import market, offline_exchange

    @contextmanager
    def case():
        cfg = simulation_config(template, pair, timeframe=timeframe, entry=entry, exit_=exit_)
        for leg, kind in (("entry", entry), ("exit", exit_)):
            cfg[f"{leg}_pricing"]["price_side"] = "same" if kind == "limit" else "other"
        cfg["fee"] = fee
        cfg.update(config_update or {})
        mkt = market(pair, step=step, routed=pair.endswith("/USDC"))
        book = LocalBook(pair)
        # Only mock I/O: local depth, funding/price observations, notifications.
        with offline_exchange(cfg, [mkt]) as ex, monkeypatch.context() as mp:
            mp.setattr(ex._api, "fetch_l2_order_book", book.snapshot)
            mp.setattr(ExchangeResolver, "load_exchange", lambda *args, **kwargs: ex)
            mp.setattr("freqtrade.freqtradebot.RPCManager", MagicMock())
            if timeframe == "4h":
                assert "4h" not in ex.timeframes
                # Local candle feed only. No request at this resolution is ever allowed.
                mp.setattr(ex._api, "timeframes", {**ex._api.timeframes, "4h": "local"})

            def observations(combos, *, since_ms, **kwargs):
                dates = pd.date_range(
                    pd.to_datetime(since_ms, unit="ms", utc=True),
                    datetime.now(UTC),
                    freq="h",
                )
                assert all(symbol == pair and tf == "1h" for symbol, tf, _ in combos)
                assert {kind for _, _, kind in combos} == {
                    CandleType.FUTURES,
                    CandleType.FUNDING_RATE,
                }
                return {
                    (pair, "1h", CandleType.FUTURES): pd.DataFrame({"date": dates, "open": PRICE}),
                    (pair, "1h", CandleType.FUNDING_RATE): pd.DataFrame(
                        {"date": dates, "funding_rate": funding_rate}
                    ),
                }

            mp.setattr(ex, "refresh_latest_ohlcv", observations)
            bot = FreqtradeBot(cfg)
            assert bot.config["dry_run"] is True and bot.exchange is ex
            assert bot.exchange.__class__.__name__ == "Deribit"
            assert ex.precisionMode == ccxt.TICK_SIZE
            mp.setattr(bot.strategy, "leverage", lambda **kwargs: leverage)
            try:
                yield bot, book
            finally:
                # Close only task-owned local resources. offline_exchange closes the client.
                bot.strategy.ft_bot_cleanup()
                bot.dataprovider.close()
                bot.rpc.cleanup()

    return case()


def record_bot_roles(
    bot, trade, timeframe, scenario, roles, expected, *, attempted=None, outcome="filled"
):
    """Verify the exact observed fill path before appending a supplemental scenario trace."""
    import json
    import os
    from decimal import Decimal
    from pathlib import Path

    orders = trade.orders
    assert not trade.is_open and len(orders) == len(expected) == len(roles)
    exposure = Decimal(0)
    legs = []
    for order, role, quantity in zip(orders, roles, expected, strict=True):
        actual = Decimal(str(order.safe_filled))
        assert actual == Decimal(str(quantity))
        assert order.side in (trade.entry_side, trade.exit_side)
        exposure += actual if order.side == trade.entry_side else -actual
        assert exposure >= 0
        legs.append(
            {
                "role": role,
                "side": order.side,
                "status": order.status,
                "type": order.order_type,
                "trigger": order.stop_price,
                "price": order.safe_price,
                "expected_quantity": quantity,
                "filled_quantity": float(actual),
                "payload_quantity": None,
                "remaining_exposure": str(exposure),
            }
        )
    assert exposure == 0
    directory = os.environ.get("DERIBIT_EVIDENCE_DIR")
    if not directory:
        return
    name = f"supplemental-bot-{os.getpid()}.jsonl"
    pair = trade.pair
    row = {
        "case_id": f"bot/{pair}/{trade.trade_direction}/{timeframe}/{scenario}",
        "layer": "bot",
        "pair": pair,
        "route": "linear" if ":" in pair else "routed" if pair.endswith("/USDC") else "native",
        "direction": trade.trade_direction,
        "timeframe": timeframe,
        "timeframe_source": "locally-derived-4h" if timeframe == "4h" else "native-interval",
        "price_source": "synthetic order book",
        "role": scenario,
        "attempted_protection": attempted,
        "observed_exit_reason": trade.exit_reason,
        "result": "PASS",
        "outcome": outcome,
        "entry_stake": 60,
        "leverage": trade.leverage,
        "step": trade.amount_precision,
        "price": orders[0].safe_price,
        "raw_multiplier": bot.exchange.markets[pair]["contractSize"],
        "configured_tif": bot.strategy.order_time_in_force,
        "legs": legs,
        "remaining_exposure": str(exposure),
        "evidence_location": name,
    }
    path = Path(directory) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
