"""Deribit linear and spot quantities are coins, not a count of contracts."""

from decimal import Decimal

import pytest

from freqtrade.enums import MarginMode, TradingMode
from tests.deribit_helpers import capture_orders, expected_base, market, offline_exchange


BTC = "BTC/USDC:USDC"


def config_for(config, pair, timeframe="5m"):
    swap = ":" in pair
    return {
        **config,
        "dry_run": True,
        "trading_mode": TradingMode.FUTURES if swap else TradingMode.SPOT,
        "margin_mode": MarginMode.ISOLATED if swap else MarginMode.NONE,
        "stake_currency": pair.split("/")[1].split(":")[0],
        "timeframe": timeframe,
    }


@pytest.mark.parametrize(
    ("pair", "side", "closing"),
    [
        (BTC, "buy", False),
        (BTC, "sell", True),
        (BTC, "sell", False),
        (BTC, "buy", True),
        ("BTC/USDC", "buy", False),
        ("BTC/USDC", "sell", False),
    ],
    ids=["open-long", "close-long", "open-short", "close-short", "spot-buy", "spot-sell"],
)
def test_first_gate(default_conf, monkeypatch, pair, side, closing):
    mkt = market(pair, step=0.0001)
    with offline_exchange(config_for(default_conf, pair), [mkt]) as ex:
        with capture_orders(monkeypatch, ex, filled="full", average=60000) as requests:
            order = ex.create_order(
                pair=pair,
                ordertype="limit",
                side=side,
                amount=0.001,
                rate=60000,
                leverage=1,
                reduceOnly=closing,
            )
        [(endpoint, payload)] = requests
        print(f"{pair} {side} close={closing} payload={payload} filled={order['filled']}")
        assert endpoint == side
        assert payload["instrument_name"] == mkt["id"]
        assert Decimal(payload["amount"]) == expected_base("0.001", "0.0001")
        assert bool(payload.get("reduce_only", False)) == closing
        assert Decimal(str(order["filled"])) == Decimal("0.001")


@pytest.mark.parametrize(
    ("pair", "raw", "multiplier", "step", "minimum", "want"),
    [
        (BTC, "0.00083333333333333", 0.0001, 0.0001, 0.0001, ".0008"),
        (BTC, ".00125916", 0.0001, 0.0001, 0.0001, ".0012"),
        (BTC, ".0001", 0.0001, 0.0001, 0.0001, ".0001"),
        (BTC, ".00019999", 0.0001, 0.0001, 0.0001, ".0001"),
        (BTC, ".0002", 0.0001, 0.0001, 0.0001, ".0002"),
        ("ADA/USDC:USDC", "123", 10, 10, 10, "120"),
        ("LINK/USDC:USDC", "12.9", 1, 1, 1, "12"),
        ("AVAX/USDC:USDC", "1.37", 10, 0.25, 0.5, "1.25"),
        ("BNB/USDT:USDT", "2.49", 1, 0.25, 0.25, "2.25"),
        ("BTC/USDC", ".00123456789", 1, 0.00000001, 0.00000001, ".00123456"),
    ],
)
def test_numeric_units(default_conf, monkeypatch, pair, raw, multiplier, step, minimum, want):
    mkt = market(pair, contract_size=multiplier, step=step, minimum=minimum)
    with offline_exchange(config_for(default_conf, pair), [mkt]) as ex:
        assert ex.markets[pair]["contractSize"] == multiplier
        assert ex.get_contract_size(pair) == 1
        assert Decimal(str(ex.amount_to_contract_precision(pair, float(raw)))) == Decimal(want)
        assert expected_base(raw, step) == Decimal(want)
        with capture_orders(monkeypatch, ex, filled="full", average=60000) as calls:
            order = ex.create_order(
                pair=pair, ordertype="limit", side="buy", amount=float(raw), rate=60000, leverage=1
            )
        assert len(calls) == 1
        assert Decimal(calls[0][1]["amount"]) == Decimal(want) <= Decimal(raw)
        assert Decimal(str(order["filled"])) == Decimal(want)


@pytest.mark.parametrize("entry_side", ["buy", "sell"])
def test_partial_fill_then_remaining_close(default_conf, monkeypatch, entry_side):
    cfg = config_for(default_conf, BTC)
    mkt = market(BTC)
    with offline_exchange(cfg, [mkt]) as ex:
        with capture_orders(monkeypatch, ex, filled=".0004", average=60000) as calls:
            order = ex.create_order(
                pair=BTC, ordertype="limit", side=entry_side, amount=0.001, rate=60000, leverage=3
            )
        assert len(calls) == 1 and Decimal(calls[0][1]["amount"]) == Decimal(".001")
        assert Decimal(str(order["filled"])) == Decimal(".0004")
        assert Decimal(str(order["remaining"])) == Decimal(".0006")
        assert Decimal(str(order["cost"])) == Decimal(24)
        exit_side = "sell" if entry_side == "buy" else "buy"
        with capture_orders(monkeypatch, ex, filled="full", average=60000) as calls:
            result = ex.create_order(
                pair=BTC,
                ordertype="market",
                side=exit_side,
                amount=order["filled"],
                rate=60000,
                leverage=3,
                reduceOnly=True,
            )
        assert len(calls) == 1 and Decimal(calls[0][1]["amount"]) == Decimal(".0004")
        assert calls[0][1]["reduce_only"] is True
        assert result["remaining"] == 0


@pytest.mark.parametrize("side", ["sell", "buy"])
@pytest.mark.parametrize("ordertype", ["market", "limit"])
@pytest.mark.parametrize("ref", [None, "last", "mark", "index"])
def test_protection_payload(default_conf, monkeypatch, side, ordertype, ref):
    cfg = config_for(default_conf, BTC)
    opts = {
        "stoploss": ordertype,
        "stoploss_on_exchange": True,
        "stoploss_on_exchange_limit_ratio": 0.99,
    }
    if ref is not None:
        opts["stoploss_price_type"] = ref
    with offline_exchange(cfg, [market(BTC)]) as ex:
        with capture_orders(monkeypatch, ex) as calls:
            ex.create_stoploss(BTC, 0.0006, 100, opts, side, 3)
        [(endpoint, payload)] = calls
        print(f"protect {side} {ordertype} {ref} {payload}")
        assert endpoint == side
        assert payload["instrument_name"] == "BTC_USDC-PERPETUAL"
        assert payload["type"] == f"stop_{ordertype}"
        assert payload["reduce_only"] is True
        assert Decimal(payload["amount"]) == Decimal(".0006")
        assert Decimal(payload["trigger_price"]) == Decimal(100)
        assert payload["trigger"] == f"{ref or 'last'}_price"
        if ordertype == "limit":
            assert Decimal(payload["price"]) == (99 if side == "sell" else 101)
        else:
            assert "price" not in payload


def test_original_multiplier_negative_control(default_conf, monkeypatch):
    from freqtrade.exchange import Exchange

    with offline_exchange(config_for(default_conf, BTC), [market(BTC)]) as ex:
        monkeypatch.setattr(ex, "get_contract_size", Exchange.get_contract_size.__get__(ex))
        with capture_orders(monkeypatch, ex, filled="full", average=60000) as requests:
            order = ex.create_order(
                pair=BTC, ordertype="limit", side="buy", amount=0.001, rate=60000, leverage=1
            )
        assert Decimal(requests[0][1]["amount"]) == Decimal(10)
        assert Decimal(str(order["filled"])) == Decimal(".001")
        assert Decimal(requests[0][1]["amount"]) != expected_base(".001", ".0001")


def test_other_exchange_contract_counts(default_conf):
    from freqtrade.exchange import Exchange
    from tests.deribit_helpers import offline_transport

    cfg = config_for(default_conf, BTC)
    cfg["exchange"] = {"name": "bybit", "enable_ws": False}
    with offline_transport():
        ex = Exchange(cfg, validate=False)
        try:
            ex._markets = {BTC: market(BTC)}
            assert ex._api.id == "bybit"
            assert ex.get_contract_size(BTC) == 0.0001
            assert ex._amount_to_contracts(BTC, 0.001) == 10
            order = ex._order_contracts_to_amount({"symbol": BTC, "amount": 10.0, "filled": 4.0})
            assert order["amount"] == 0.001 and order["filled"] == 0.0004
        finally:
            ex.close()


@pytest.mark.parametrize("raw", [0, -1, 0.00009999, float("nan"), float("inf")])
def test_invalid_units_never_submitted(default_conf, monkeypatch, raw):
    from freqtrade.exceptions import FreqtradeException

    with offline_exchange(config_for(default_conf, BTC), [market(BTC)]) as ex:
        with capture_orders(monkeypatch, ex) as calls:
            with pytest.raises(FreqtradeException):
                ex.create_order(
                    pair=BTC,
                    ordertype="market",
                    side="sell",
                    amount=raw,
                    rate=60000,
                    leverage=1,
                    reduceOnly=True,
                )
            assert calls == []


@pytest.mark.parametrize(
    ("raw", "amount_max", "cost_min", "cost_max"),
    [
        (0.49, None, None, None),
        (1.5, 1.25, None, None),
        (1, None, 11, None),
        (1, None, None, 9),
        (1.5, 1.75, 0.7, 10.5),
    ],
)
def test_both_market_limits_fail_closed(
    default_conf, monkeypatch, raw, amount_max, cost_min, cost_max
):
    from freqtrade.exceptions import FreqtradeException

    m = market(BTC, step=0.25, minimum=0.5, contract_size=10)
    m["limits"]["amount"]["max"] = amount_max
    m["limits"]["cost"] = {"min": cost_min, "max": cost_max}
    with offline_exchange(config_for(default_conf, BTC), [m]) as ex:
        with capture_orders(monkeypatch, ex) as calls:
            with pytest.raises(FreqtradeException):
                ex.create_order(
                    pair=BTC,
                    ordertype="limit",
                    side="sell",
                    amount=raw,
                    rate=10,
                    leverage=3,
                    reduceOnly=True,
                )
            assert calls == []


@pytest.mark.parametrize("leverage", [1, 3])
@pytest.mark.parametrize("reserve", [0, 0.05])
def test_minimum_stake(default_conf, leverage, reserve):
    cfg = config_for(default_conf, BTC)
    cfg["amount_reserve_percent"] = reserve
    with offline_exchange(cfg, [market(BTC)]) as ex:
        result = ex.get_min_pair_stake_amount(BTC, 60000, 0, leverage)
        assert result == pytest.approx(6 * (1 + reserve) / leverage)


def test_local_sentinel_blocks_all_transport(default_conf):
    import asyncio
    import socket

    import ccxt
    import ccxt.async_support as async_ccxt
    import ccxt.pro as ws_ccxt

    from tests.deribit_helpers import offline_transport

    with offline_transport():
        with pytest.raises((AssertionError, PermissionError)):
            socket.create_connection(("127.0.0.1", 9))
        with pytest.raises((AssertionError, PermissionError)):
            asyncio.run(asyncio.open_connection("127.0.0.1", 9))
        with pytest.raises(AssertionError, match="forbids"):
            ccxt.deribit().sign("sentinel")
        for cls in (async_ccxt.deribit, ws_ccxt.deribit):
            with pytest.raises(AssertionError, match="forbids"):
                cls().sign("sentinel")


PRICES = {
    "market": None,
    "limit-GTC": None,
    "limit-IOC": "immediate_or_cancel",
    "limit-FOK": "fill_or_kill",
}
INTERVALS = ["1m", "3m", "5m", "10m", "15m", "30m", "1h", "2h", "3h", "6h", "12h", "1d", "4h"]
CORE = [(f"{b}/USDC", "long") for b in ["BTC", "ETH", "SOL", "XRP"]] + [("BTC/USDT", "long")]
CORE += [
    (f"{b}/USDC:USDC", side) for b in ["BTC", "ETH", "SOL", "XRP"] for side in ["long", "short"]
]


@pytest.mark.parametrize("pair,direction", CORE)
@pytest.mark.parametrize("timeframe", INTERVALS)
def test_core_request_grid(default_conf, monkeypatch, pair, direction, timeframe):
    from hashlib import sha256
    from itertools import product

    from freqtrade.exceptions import OperationalException
    from tests.deribit_replay import record_roundtrip, synthetic_bars

    # Native vs derived is tested in this exact timeframe context, not just included in a case ID.
    bars = synthetic_bars(timeframe, count=3)
    assert len(bars) == 3
    bars_sha256 = sha256(bars.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    assert bars.iloc[0]["date"] < bars.iloc[1]["date"] < bars.iloc[2]["date"]
    price = float(bars.iloc[1]["close"])
    assert price == 60000
    step = "0.0001"
    fut = ":" in pair
    routed = not fut and pair.endswith("/USDC")
    raw_multiplier = 0.0001 if fut else 1
    mkt = market(pair, step=step, minimum=step, contract_size=raw_multiplier, routed=routed)
    cfg = config_for(default_conf, pair, timeframe)
    want = expected_base(Decimal(60) / Decimal(str(price)), step)
    with offline_exchange(cfg, [mkt]) as ex:
        if timeframe == "4h":
            with pytest.raises(OperationalException):
                ex.validate_timeframes(timeframe)
        else:
            ex.validate_timeframes(timeframe)
        assert ex.market_is_tradable(ex.markets[pair])
        for entry, exit_ in product(PRICES, repeat=2):
            with capture_orders(monkeypatch, ex, filled="full", average=price) as calls:
                observed = []
                for i, label in enumerate((entry, exit_)):
                    side = (
                        ("buy" if direction == "long" else "sell")
                        if i == 0
                        else ("sell" if direction == "long" else "buy")
                    )
                    typ, _, tif = label.partition("-")
                    # Only the *filled* entry determines the maximum close.
                    qty = float(want) if i == 0 else observed[0]["filled"]
                    receipt = ex.create_order(
                        pair=pair,
                        ordertype=typ,
                        side=side,
                        amount=qty,
                        rate=price,
                        leverage=1,
                        time_in_force=tif or "GTC",
                        reduceOnly=fut and i == 1,
                    )
                    endpoint, payload = calls[-1]
                    assert endpoint == side and payload["type"] == typ
                    assert payload["instrument_name"] == mkt["id"]
                    assert Decimal(payload["amount"]) == want and "contracts" not in payload
                    assert payload.get("reduce_only", False) is (fut and i == 1)
                    if typ == "market":
                        assert "price" not in payload and "time_in_force" not in payload
                    else:
                        assert Decimal(payload["price"]) == Decimal(str(price))
                        assert payload.get("time_in_force", "good_til_cancelled") == (
                            PRICES[label] or "good_til_cancelled"
                        )
                    assert Decimal(str(receipt["filled"])) == want
                    assert Decimal(str(receipt["amount"])) == want
                    assert receipt["remaining"] == 0
                    observed.append(receipt)
            assert len(calls) == 2
            rem = Decimal(str(observed[0]["filled"])) - Decimal(str(observed[1]["filled"]))
            assert rem == 0
            record_roundtrip(
                "request",
                pair,
                direction,
                timeframe,
                entry,
                exit_,
                route="linear" if fut else ("routed" if routed else "native"),
                stake=60,
                leverage=1,
                price=price,
                step=step,
                raw_multiplier=raw_multiplier,
                expected_quantity=want,
                payload_quantity=[p["amount"] for _, p in calls],
                filled_quantity=[o["filled"] for o in observed],
                remaining_exposure=rem,
                payloads=[p for _, p in calls],
                leg_sides=[endpoint for endpoint, _ in calls],
                serialized_types=[payload["type"] for _, payload in calls],
                candle_sha256=bars_sha256,
            )


@pytest.mark.parametrize(
    ("tif", "filled", "raw_state", "want_status"),
    [
        ("IOC", ".001", "filled", "closed"),
        ("ioc", ".0004", "cancelled", "canceled"),
        ("IOC", "0", "cancelled", "canceled"),
        ("FOK", ".001", "filled", "closed"),
        ("fok", "0", "cancelled", "canceled"),
        ("GTC", "0", "open", "open"),
        ("gtc", ".0004", "open", "open"),
        ("GTC", ".0004", "cancelled", "canceled"),
        ("GTC", "0", "rejected", "rejected"),
        ("GTC", "0", "expired", "expired"),
    ],
)
def test_fabricated_execution_receipts(
    default_conf, monkeypatch, tif, filled, raw_state, want_status
):
    """Fabricated matching-engine outcomes; verifies parsing, not venue execution."""
    with offline_exchange(config_for(default_conf, BTC), [market(BTC)]) as ex:
        ex.validate_order_time_in_force({"entry": tif, "exit": tif})
        with capture_orders(
            monkeypatch, ex, filled=filled, average=60000, state=raw_state, include_fill=True
        ) as calls:
            order = ex.create_order(
                pair=BTC,
                ordertype="limit",
                side="sell",
                amount=0.001,
                rate=60000,
                leverage=3,
                time_in_force=tif,
                reduceOnly=True,
            )
        assert len(calls) == 1 and calls[0][1]["reduce_only"] is True
        assert order["status"] == want_status and order["timeInForce"] == tif.upper()
        assert Decimal(str(order["amount"])) == Decimal(".001")
        assert Decimal(str(order["filled"])) == Decimal(filled)
        assert Decimal(str(order["remaining"])) == Decimal(".001") - Decimal(filled)
        assert Decimal(str(order["cost"])) == Decimal(filled) * 60000
        if Decimal(filled):
            [trade] = order["trades"]
            assert trade["id"] == "SIM-FILL-1"
            assert Decimal(str(trade["amount"])) == Decimal(filled)
            assert Decimal(str(trade["cost"])) == Decimal(filled) * 60000
            assert trade["fee"] == {"cost": 0.0024, "currency": "USDC"}
        else:
            assert order["trades"] == []


@pytest.mark.parametrize("stop_field", ["stop_price", "trigger_price"])
def test_stop_receipt_aliases(default_conf, monkeypatch, stop_field):
    with offline_exchange(config_for(default_conf, BTC), [market(BTC)]) as ex:
        with capture_orders(monkeypatch, ex, state="untriggered", stop_field=stop_field) as calls:
            order = ex.create_stoploss(BTC, 0.001, 59000, {"stoploss": "market"}, "sell", 1)
        assert len(calls) == 1 and order["status"] == "open"
        assert order["triggerPrice"] == order["stopPrice"] == 59000


@pytest.mark.parametrize("tif", ["PO", "GTD", "INVALID"])
def test_unsupported_tif(default_conf, monkeypatch, tif):
    from freqtrade.exceptions import FreqtradeException

    with offline_exchange(config_for(default_conf, BTC), [market(BTC)]) as ex:
        with capture_orders(monkeypatch, ex) as calls:
            with pytest.raises(FreqtradeException):
                ex.validate_order_time_in_force({"entry": tif, "exit": "GTC"})
            with pytest.raises(FreqtradeException):
                ex.create_order(
                    pair=BTC,
                    ordertype="limit",
                    side="buy",
                    amount=0.001,
                    rate=60000,
                    leverage=1,
                    time_in_force=tif,
                )
            assert calls == []


@pytest.mark.parametrize(
    "name",
    [
        "market_limit",
        "take_limit",
        "take_market",
        "trailing_stop",
        "post_only",
        "advanced",
        "bogus",
    ],
)
def test_unsupported_api_types_are_not_substituted(default_conf, monkeypatch, name):
    from freqtrade.exceptions import FreqtradeException

    with offline_exchange(config_for(default_conf, BTC), [market(BTC)]) as ex:
        with capture_orders(monkeypatch, ex) as calls:
            with pytest.raises(FreqtradeException):
                ex.create_order(
                    pair=BTC, ordertype=name, side="buy", amount=0.001, rate=60000, leverage=1
                )
            assert calls == []


@pytest.mark.parametrize("key", ["is_csr", "is_cbe_routed"])
@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("stop_type", ["market", "limit"])
def test_spot_route_capabilities(default_conf, monkeypatch, key, routed, stop_type):
    from freqtrade.exceptions import FreqtradeException

    pair = "BTC/USDC" if routed else "BTC/USDT"
    mkt = market(pair, routed=routed)
    del mkt["info"]["is_cbe_routed" if key == "is_csr" else "is_csr"]
    with offline_exchange(config_for(default_conf, pair), [mkt]) as ex:
        with capture_orders(monkeypatch, ex) as calls:
            if routed and stop_type == "market":
                with pytest.raises(FreqtradeException):
                    ex.create_stoploss(pair, 0.001, 59000, {"stoploss": stop_type}, "sell", 1)
                assert calls == []
            else:
                ex.create_stoploss(pair, 0.001, 59000, {"stoploss": stop_type}, "sell", 1)
                [(which, payload)] = calls
                assert which == "sell" and not payload.get("reduce_only")
                assert payload["type"] == f"stop_{stop_type}"
                assert payload["trigger"] == "last_price"


@pytest.mark.parametrize("ref", ["mark", "index", "unknown"])
def test_routed_stop_rejects_unavailable_trigger(default_conf, monkeypatch, ref):
    from freqtrade.exceptions import FreqtradeException

    pair = "BTC/USDC"
    with offline_exchange(config_for(default_conf, pair), [market(pair, routed=True)]) as ex:
        with capture_orders(monkeypatch, ex) as calls:
            with pytest.raises(FreqtradeException):
                ex.create_stoploss(
                    pair, 0.001, 59000, {"stoploss": "limit", "stoploss_price_type": ref}, "sell", 1
                )
            assert calls == []


@pytest.mark.parametrize("value", [None, 0, -0.0001, "invalid", float("inf")])
def test_invalid_step_rejected(default_conf, monkeypatch, value):
    from freqtrade.exceptions import FreqtradeException

    with offline_exchange(config_for(default_conf, BTC), [market(BTC)]) as ex:
        ex.markets[BTC]["precision"]["amount"] = value
        with capture_orders(monkeypatch, ex) as calls:
            with pytest.raises(FreqtradeException):
                ex.create_order(
                    pair=BTC, ordertype="limit", side="buy", amount=0.001, rate=60000, leverage=1
                )
            assert calls == []


def test_numeric_metadata_strings(default_conf, monkeypatch):
    with offline_exchange(config_for(default_conf, BTC), [market(BTC)]) as ex:
        ex.markets[BTC]["contractSize"] = "0.0001"
        ex.markets[BTC]["limits"]["amount"]["min"] = "0.0001"
        with capture_orders(monkeypatch, ex, filled="full", average=60000) as calls:
            ex.create_order(
                pair=BTC, ordertype="limit", side="buy", amount=0.001, rate=60000, leverage=1
            )
        assert len(calls) == 1 and Decimal(calls[0][1]["amount"]) == Decimal(".001")


@pytest.mark.parametrize("short", [False, True], ids=["long", "short"])
def test_bot_intent_serializes_without_recomputing_exposure(default_conf_usdt, monkeypatch, short):
    """Use each real bot intent twice: a guarded serialization observer, and its dry wallet.

    The observer is a separate, test-only exchange object. The running bot's dry flag is never
    overridden. An erroneous bot amount, side, leverage or reduction flag is passed through as-is.
    """
    from freqtrade.enums import ExitCheckTuple, ExitType
    from freqtrade.persistence import Trade
    from tests.deribit_bot_helpers import PRICE, create_bot_case

    with (
        create_bot_case(
            default_conf_usdt, BTC, monkeypatch, entry="market", exit_="market", leverage=3
        ) as (bot, book),
        offline_exchange(bot.config, [market(BTC)], exchange_cls=type(bot.exchange)) as observer,
    ):
        assert observer is not bot.exchange and observer._config is not bot.config
        seen = []
        for method in ("create_order", "create_stoploss"):
            dry_method = getattr(bot.exchange, method)

            def tap(*, _name=method, _dry=dry_method, **intent):
                assert bot.config["dry_run"] and bot.exchange._config["dry_run"]
                with capture_orders(
                    monkeypatch,
                    observer,
                    filled="full" if _name == "create_order" else "0",
                    average=PRICE,
                ) as intercepted:
                    getattr(observer, _name)(**intent)
                assert len(intercepted) == 1
                seen.append((_name, deepcopy_intent(intent), *intercepted[0]))
                return _dry(**intent)

            monkeypatch.setattr(bot.exchange, method, tap)
        book.set_side("sell" if short else "buy")
        assert bot.execute_entry(BTC, 20, price=PRICE, is_short=short)
        (trade,) = Trade.get_open_trades()
        assert trade.leverage == 3 and trade.amount == 0.001
        book.set_side(trade.exit_side)
        assert bot.execute_trade_exit(
            trade, PRICE, ExitCheckTuple(ExitType.PARTIAL_EXIT), sub_trade_amt=0.0004
        )
        assert trade.amount == 0.0006
        assert bot.create_stoploss_order(trade, PRICE * (1.05 if short else 0.95))
        bot.cancel_stoploss_on_exchange(trade)
        assert bot.execute_trade_exit(trade, PRICE, ExitCheckTuple(ExitType.EXIT_SIGNAL))
        assert not trade.is_open
        assert len(seen) == 4
        assert [method for method, _, _, _ in seen] == [
            "create_order",
            "create_order",
            "create_stoploss",
            "create_order",
        ]
        assert [p.get("reduce_only", False) for _, _, _, p in seen] == [False, True, True, True]
        assert [side for _, _, side, _ in seen] == [trade.entry_side] + [trade.exit_side] * 3
        for (_, intent, _, payload), expected in zip(
            seen, [".001", ".0004", ".0006", ".0006"], strict=True
        ):
            assert Decimal(str(intent["amount"])) == Decimal(expected) == Decimal(payload["amount"])
        print(f"bot intent bridge {short=} {seen=}")


def deepcopy_intent(intent):
    # Only copy the public numeric/direction fields that are part of the handoff evidence.
    return {
        key: value
        for key, value in intent.items()
        if key in {"pair", "side", "amount", "leverage", "reduceOnly", "stop_price"}
    }


@pytest.mark.parametrize("state", ["conflict", "missing-identity"])
def test_nonidentifiable_route_rejects_protection(default_conf, monkeypatch, state):
    from freqtrade.exceptions import FreqtradeException

    pair = "BTC/USDC"
    m = market(pair, routed=True)
    if state == "conflict":
        m["info"]["is_csr"] = False
    else:
        del m["info"]["instrument_name"]
    with offline_exchange(config_for(default_conf, pair), [m]) as ex:
        with capture_orders(monkeypatch, ex) as calls:
            with pytest.raises(FreqtradeException):
                ex.create_stoploss(pair, 0.001, 59000, {"stoploss": "market"}, "sell", 1)
            assert calls == []


@pytest.mark.parametrize("ratio", [0, -1, 1.1])
def test_invalid_stop_ratio_rejected(default_conf, monkeypatch, ratio):
    from freqtrade.exceptions import FreqtradeException

    with offline_exchange(config_for(default_conf, BTC), [market(BTC)]) as ex:
        with capture_orders(monkeypatch, ex) as calls:
            with pytest.raises(FreqtradeException):
                ex.create_stoploss(
                    BTC,
                    0.001,
                    59000,
                    {"stoploss": "limit", "stoploss_on_exchange_limit_ratio": ratio},
                    "sell",
                    1,
                )
            assert calls == []
