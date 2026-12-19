"""Offline Deribit capability tests. Only transport endpoints receive fabricated replies."""

from copy import deepcopy
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import ccxt
import pandas as pd
import pytest

from freqtrade.commands.data_commands import start_download_data
from freqtrade.data.history import get_datahandler, load_pair_history
from freqtrade.enums import CandleType, MarginMode, RunMode, TradingMode
from freqtrade.exceptions import ConfigurationError, ExchangeError, OperationalException
from freqtrade.exchange import Deribit
from freqtrade.resolvers import ExchangeResolver
from tests.deribit_bot_helpers import BTC_PERP, BTC_SPOT, EPOCH, PRICE, simulation_config
from tests.deribit_helpers import market, offline_exchange, offline_transport


HOUR = 3_600_000
MINUTE = 60_000
TF = {
    "1m": "1",
    "3m": "3",
    "5m": "5",
    "10m": "10",
    "15m": "15",
    "30m": "30",
    "1h": "60",
    "2h": "120",
    "3h": "180",
    "6h": "360",
    "12h": "720",
    "1d": "1D",
}


@pytest.mark.parametrize("pair", [BTC_SPOT, BTC_PERP])
def test_discovery_resolution_units_modes(default_conf_usdt, pair):
    cfg = simulation_config(default_conf_usdt, pair)
    m = market(pair)
    with offline_exchange(cfg, [m]) as ex:
        assert type(ex) is Deribit
        assert ex.precisionMode == ccxt.TICK_SIZE
        assert ex._supported_trading_mode_margin_pairs == [
            (TradingMode.SPOT, MarginMode.NONE),
            (TradingMode.FUTURES, MarginMode.ISOLATED),
        ]
        assert ex.get_markets(tradable_only=True, active_only=True).keys() == {pair}
        assert ex.get_pair_base_currency(pair) == "BTC"
        assert ex.get_pair_quote_currency(pair) == cfg["stake_currency"]
        assert ex.get_contract_size(pair) == 1
        ex.validate_stakecurrency(cfg["stake_currency"])
        with pytest.raises(ConfigurationError):
            ex.validate_stakecurrency("NOT-A-QUOTE")
        for name, resolution in TF.items():
            ex.validate_timeframes(name)
            assert ex._api.timeframes[name] == resolution
        for name in ("4h", "8h", "1w"):
            with pytest.raises(ConfigurationError, match="timeframe"):
                ex.validate_timeframes(name)
        if ":" in pair:
            assert m["expiry"] and ex.market_is_future(m)
        else:
            with_reported_leverage = deepcopy(m)
            with_reported_leverage["limits"]["leverage"]["max"] = 50
            assert ex.market_is_spot(with_reported_leverage) and ex.get_max_leverage(pair, 60) == 1


def test_default_resolver_mode_is_spot(default_conf_usdt):
    cfg = simulation_config(default_conf_usdt, BTC_SPOT)
    cfg.pop("trading_mode")
    cfg.pop("margin_mode")
    with offline_exchange(cfg, [market(BTC_SPOT)]) as ex:
        assert type(ex) is Deribit
        assert ex.trading_mode == TradingMode.SPOT and ex.margin_mode == MarginMode.NONE


@pytest.mark.parametrize(
    ("mode", "margin"),
    [("spot", "isolated"), ("spot", "cross"), ("margin", "isolated"), ("futures", "cross")],
)
def test_reject_unsupported_modes(default_conf_usdt, mode, margin):
    cfg = simulation_config(default_conf_usdt, BTC_PERP)
    with offline_exchange(cfg, [market(BTC_PERP)]) as ex:
        with pytest.raises(ConfigurationError):
            ex.validate_trading_mode_and_margin_mode(TradingMode(mode), MarginMode(margin))


@pytest.mark.parametrize(
    ("live", "dry", "demo"),
    [(True, True, False), (True, False, False), (False, False, False), (False, True, True)],
)
def test_refuses_before_client_init(default_conf_usdt, monkeypatch, live, dry, demo):
    cfg = simulation_config(default_conf_usdt, BTC_PERP)
    cfg.update(dry_run=dry, runmode=RunMode.LIVE if live else RunMode.DRY_RUN)
    cfg["exchange"]["demo_trading"] = demo
    with offline_transport():
        init = Mock(side_effect=AssertionError("unexpected client construction"))
        monkeypatch.setattr(Deribit, "_init_ccxt", init)
        with pytest.raises(ConfigurationError, match=r"(?i)(simulation|testnet|dry_run|demo)"):
            ExchangeResolver.load_exchange(cfg, validate=False)
        init.assert_not_called()


@pytest.mark.parametrize(
    ("bits", "raw"),
    [
        ({"active": False}, {}),
        ({"future": True, "swap": False, "type": "future"}, {"settlement_period": "month"}),
        ({"option": True}, {"kind": "option"}),
        ({"linear": False, "inverse": True, "settle": "BTC"}, {}),
        ({"settle": "EUR"}, {}),
        ({}, {"settlement_period": "month"}),
        ({}, {"kind": "future_combo"}),
        ({"quote": "EUR", "settle": "EUR"}, {}),
    ],
)
def test_market_rejection(default_conf_usdt, bits, raw):
    m = market(BTC_PERP)
    m.update(bits)
    m["info"].update(raw)
    cfg = simulation_config(default_conf_usdt, BTC_PERP)
    with offline_exchange(cfg, [market(BTC_PERP)]) as ex:
        assert not ex.market_is_tradable(m)


def test_stake_limits_respect_quote_vs_base(default_conf_usdt):
    cfg = simulation_config(default_conf_usdt, BTC_PERP)
    m = market(BTC_PERP, minimum=0.0001)
    with offline_exchange(cfg, [m]) as ex:
        assert ex.get_min_pair_stake_amount(BTC_PERP, PRICE, 0, 1) == 6
        assert ex.get_min_pair_stake_amount(BTC_PERP, PRICE, 0, 3) == 2
        ex._config["amount_reserve_percent"] = 0.05
        assert ex.get_min_pair_stake_amount(BTC_PERP, PRICE, 0, 1) == pytest.approx(6.3)
        limits = ex.markets[BTC_PERP]["limits"]
        limits["cost"] = {"min": 9, "max": 120}
        limits["amount"]["max"] = 0.001
        assert ex.get_min_pair_stake_amount(BTC_PERP, PRICE, 0, 3) == pytest.approx(3.15)
        assert ex.get_max_pair_stake_amount(BTC_PERP, PRICE, 3) == pytest.approx(20)


@pytest.mark.parametrize(
    ("maximum", "normalized", "want"),
    [("10", 10, 10), (3, 5, 3), (None, None, 1), ("oops", None, 1), (0, 0, 1)],
)
def test_conservative_leverage_no_private_io(default_conf_usdt, maximum, normalized, want):
    m = market(BTC_PERP)
    m["info"]["max_leverage"] = maximum
    m["limits"]["leverage"]["max"] = normalized
    with offline_exchange(simulation_config(default_conf_usdt, BTC_PERP), [m]) as ex:
        assert ex.get_max_leverage(BTC_PERP, 100) == want
        assert not ex.get_option("uses_leverage_tiers")
        ex.fill_leverage_tiers()


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("fee", [0.0, 0.0005])
def test_liquidation_is_isolated_stake_not_wallet(default_conf_usdt, short, fee):
    m = market(BTC_PERP, max_leverage=10)
    m["taker"] = fee
    cfg = simulation_config(default_conf_usdt, BTC_PERP)
    cfg["liquidation_buffer"] = 0.05
    with offline_exchange(cfg, [m]) as ex:
        # Account equity deliberately incomparable to per-trade collateral.
        args = {
            "pair": BTC_PERP,
            "open_rate": PRICE,
            "is_short": short,
            "amount": 0.001,
            "stake_amount": 20,
            "leverage": 3,
            "wallet_balance": 1000,
            "open_trades": [],
        }
        r = 0.05 + fee
        expected = (PRICE + 20 / 0.001) / (1 + r) if short else (PRICE - 20 / 0.001) / (1 - r)
        assert ex.dry_run_liquidation_price(**args) == pytest.approx(expected)
        expected_buffer = abs(expected - PRICE) * 0.05 * (-1 if short else 1)
        assert ex.get_liquidation_price(**args) == pytest.approx(expected + expected_buffer)
        assert ex.dry_run_liquidation_price(**{**args, "amount": 0}) is None


@pytest.mark.parametrize("key", ["is_csr", "is_cbe_routed"])
@pytest.mark.asyncio
async def test_routed_history_refusal_precedes_fetch(default_conf_usdt, monkeypatch, key):
    pair = "BTC/USDC"
    m = market(pair)
    m["info"].pop("is_csr")
    m["info"].pop("is_cbe_routed")
    m["info"][key] = True
    with offline_exchange(simulation_config(default_conf_usdt, pair), [m]) as ex:
        chart = AsyncMock(side_effect=AssertionError("routed chart must not be requested"))
        trades = AsyncMock(side_effect=AssertionError("routed trades must not be requested"))
        monkeypatch.setattr(ex._api_async, "fetch_ohlcv", chart)
        monkeypatch.setattr(ex._api_async, "fetch_trades", trades)
        with pytest.raises(
            (OperationalException, ExchangeError), match=r"(?i)(rout|11060|Coinbase)"
        ):
            await ex._async_get_candle_history(pair, "5m", CandleType.SPOT, EPOCH)
        with pytest.raises(
            (OperationalException, ExchangeError), match=r"(?i)(rout|11060|Coinbase)"
        ):
            await ex._async_fetch_trades(pair, EPOCH)
        chart.assert_not_awaited()
        trades.assert_not_awaited()


def raw_rates(n=3):
    return [
        {
            "timestamp": EPOCH + i * HOUR,
            "interest_1h": str((i % 3 - 1) * 0.0001),
            "interest_8h": "0.02",
            "index_price": PRICE,
        }
        for i in range(n)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 1, 719, 720, 721])
async def test_funding_pagination_from_ccxt_to_candle(default_conf_usdt, monkeypatch, count):
    rows = raw_rates(count)
    with offline_exchange(simulation_config(default_conf_usdt, BTC_PERP), [market(BTC_PERP)]) as ex:
        requests = []

        async def reply(args):
            requests.append(args.copy())
            assert args["instrument_name"] == "BTC_USDC-PERPETUAL"
            return {
                "result": list(
                    reversed(
                        [
                            r
                            for r in rows
                            if args["start_timestamp"] <= r["timestamp"] <= args["end_timestamp"]
                        ]
                    )
                )
            }

        monkeypatch.setattr(ex._api_async, "publicGetGetFundingRateHistory", reply)
        result = await ex._async_get_historic_ohlcv(
            BTC_PERP,
            "1h",
            EPOCH,
            CandleType.FUNDING_RATE,
            until_ms=EPOCH + max(count, 1) * HOUR,
            raise_=True,
        )
        assert result[3] == [[r["timestamp"], float(r["interest_1h"])] for r in rows]
        assert len(requests) == (2 if count == 721 else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [None, "NaN", "inf", "bad"])
async def test_invalid_hourly_rate_is_not_zero_or_eight_hour(default_conf_usdt, monkeypatch, bad):
    rows = raw_rates(1)
    rows[0]["interest_1h"] = bad
    with offline_exchange(simulation_config(default_conf_usdt, BTC_PERP), [market(BTC_PERP)]) as ex:
        monkeypatch.setattr(
            ex._api_async,
            "publicGetGetFundingRateHistory",
            AsyncMock(return_value={"result": rows}),
        )
        with pytest.raises(
            (OperationalException, ExchangeError), match=r"(?i)(hour|rate|funding|interest_1h)"
        ):
            await ex._fetch_funding_rate_history(BTC_PERP, "1h", 1, EPOCH)


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("zero", [False, True])
def test_hourly_fee_sign_and_cutoffs(default_conf_usdt, short, zero):
    with offline_exchange(simulation_config(default_conf_usdt, BTC_PERP), [market(BTC_PERP)]) as ex:
        ts = pd.date_range("2025-01-01T23:00Z", periods=3, freq="h")
        usd = pd.DataFrame({"date": ts, "open": [PRICE] * 3})
        funding = pd.DataFrame({"date": ts, "funding_rate": [0 if zero else 0.0001] * 3})
        frame = ex.combine_funding_and_mark(funding, usd)
        for a, b, n in [
            (ts[0], ts[0], 0),
            (ts[0], ts[1], 1),
            (ts[0] + pd.Timedelta(seconds=1), ts[2], 2),
            (ts[0] + pd.Timedelta(minutes=2), ts[1] - pd.Timedelta(seconds=1), 0),
        ]:
            assert ex.calculate_funding_fees(frame, 0.001, short, a, b) == pytest.approx(
                (1 if short else -1) * (0 if zero else 0.006) * n
            )


def raw_order(order_id, instrument, *, status="open", amount="0.001", filled="0.0004", **more):
    return {
        "order_id": order_id,
        "instrument_name": instrument,
        "amount": amount,
        "filled_amount": filled,
        "average_price": PRICE,
        "price": PRICE,
        "direction": "buy",
        "order_type": "limit",
        "order_state": status,
        "creation_timestamp": EPOCH,
        "last_update_timestamp": EPOCH + 500,
        "time_in_force": "good_til_cancelled",
        **more,
    }


def test_open_closed_fallback_cancel_and_stops(default_conf_usdt, monkeypatch):
    m = market(BTC_PERP)
    cfg = simulation_config(default_conf_usdt, BTC_PERP)
    partial = raw_order("one", m["id"])
    complete = raw_order("two", m["id"], status="filled", filled="0.001")
    with offline_exchange(cfg, [m]) as ex, monkeypatch.context() as mp:
        closed = Mock(return_value={"result": [complete]})
        opened = Mock(return_value={"result": [partial]})
        cancel = Mock(return_value={"result": {**partial, "order_state": "cancelled"}})
        state = Mock(return_value={"result": partial})
        for name, fn in [
            ("privateGetGetOrderHistoryByInstrument", closed),
            ("privateGetGetOpenOrdersByInstrument", opened),
            ("privateGetCancel", cancel),
            ("privateGetGetOrderState", state),
        ]:
            mp.setattr(ex._api, name, fn)
        mp.setitem(ex._config, "dry_run", False)
        history = ex.fetch_orders(BTC_PERP, datetime.fromtimestamp(EPOCH / 1000, UTC))
        assert sorted(o["id"] for o in history) == ["one", "two"]
        assert closed.call_count == opened.call_count == 1
        for order in [ex.fetch_order("one", BTC_PERP), ex.cancel_order("one", BTC_PERP)]:
            assert order["amount"] == 0.001 and order["filled"] == 0.0004
            assert order["remaining"] == pytest.approx(0.0006) and order["cost"] == 24
        assert cancel.call_args.args[0]["order_id"] == "one"
        for key in ("stop_price", "trigger_price"):
            state.return_value = {"result": {**partial, "order_type": "stop_limit", key: 59000}}
            stop = ex.fetch_stoploss_order("one", BTC_PERP)
            assert stop["triggerPrice"] == stop["stopPrice"] == 59000
            assert not ex.stoploss_adjust(59000, stop, "sell")
            assert ex.stoploss_adjust(59001, stop, "sell")


@pytest.mark.parametrize("pair", [BTC_SPOT, BTC_PERP])
def test_download_command_cold_extend_repeat(
    tmp_path, default_conf_usdt, monkeypatch, pair, time_machine
):
    """Raw native Deribit transport -> current CCXT -> CLI -> on-disk backtest data."""
    m = market(pair)
    cfg = simulation_config(default_conf_usdt, pair)
    cfg.update(
        datadir=tmp_path / "candles",
        pairs=[pair],
        timeframes=["1m"],
        new_pairs_days=5,
        no_parallel_download=True,
        runmode=RunMode.UTIL_EXCHANGE,
    )
    cfg["datadir"].mkdir()  # Normal CLI configuration creates the root directory.
    start = EPOCH
    available = [start + 1100 * MINUTE]
    seen = []

    def update_range(frame_count):
        available[0] = start + frame_count * MINUTE
        cfg["timerange"] = f"{start // 1000}-{available[0] // 1000}"
        time_machine.move_to(datetime.fromtimestamp(available[0] / 1000, UTC))

    async def chart(q):
        assert q["instrument_name"] == m["id"]
        step = int(q["resolution"]) * MINUTE
        idx = max(0, (q["start_timestamp"] - start + step - 1) // step)
        # The current candle is intentionally included if requested. It is not closed.
        timestamps = list(
            range(start + idx * step, min(available[0], q["end_timestamp"]) + 1, step)
        )
        seen.append((q["resolution"], q["start_timestamp"], len(timestamps)))
        return {
            "result": {
                "status": "ok",
                "ticks": timestamps,
                "open": [PRICE] * len(timestamps),
                "close": [PRICE + 0.1] * len(timestamps),
                "high": [PRICE + 1] * len(timestamps),
                "low": [PRICE - 1] * len(timestamps),
                "volume": [0.5] * len(timestamps),
            }
        }

    async def funding(q):
        return {
            "result": [
                r
                for r in raw_rates(22)
                if q["start_timestamp"] <= r["timestamp"] <= min(available[0], q["end_timestamp"])
            ]
        }

    with offline_exchange(cfg, [m]) as ex:
        monkeypatch.setattr(ex._api_async, "publicGetGetTradingviewChartData", chart)
        funding_mock = AsyncMock(side_effect=funding)
        monkeypatch.setattr(ex._api_async, "publicGetGetFundingRateHistory", funding_mock)
        monkeypatch.setattr(ExchangeResolver, "load_exchange", lambda *a, **kw: ex)
        # CLI config parsing is exercised separately using the checked-in runnable examples.
        monkeypatch.setattr(
            "freqtrade.configuration.setup_utils_configuration", lambda *a, **kw: deepcopy(cfg)
        )
        ctype = cfg["candle_type_def"]
        for frame_count in (1100, 1200, 1200):
            update_range(frame_count)
            start_download_data({})
            df = load_pair_history(
                pair,
                "1m",
                cfg["datadir"],
                data_format="feather",
                candle_type=ctype,
                fill_up_missing=False,
            )
            assert (
                len(df) == frame_count
                and df["date"].is_unique
                and df["date"].is_monotonic_increasing
            )
            assert df["date"].iloc[0] == pd.Timestamp(start, unit="ms", tz="UTC")
            assert df["date"].iloc[-1] == pd.Timestamp(available[0] - MINUTE, unit="ms", tz="UTC")
            assert (df["volume"] == 0.5).all() and (df["low"] <= df["open"]).all()
            assert (df["close"] <= df["high"]).all()
        assert any(res == "1" and count == 1000 for res, since, count in seen)
        data = get_datahandler(cfg["datadir"], "feather")
        available_keys = set(data.ohlcv_get_available_data(cfg["datadir"], cfg["trading_mode"]))
        if ":" in pair:
            assert available_keys == {
                (pair, "1m", ctype),
                (pair, "1h", ctype),
                (pair, "1h", CandleType.FUNDING_RATE),
            }
            hourly = load_pair_history(
                pair,
                "1h",
                cfg["datadir"],
                data_format="feather",
                candle_type=CandleType.FUNDING_RATE,
                fill_up_missing=False,
            )
            assert len(hourly) > 18 and hourly.date.is_unique
            assert hourly["funding_rate"].iloc[0] == -0.0001 and 0 in hourly["funding_rate"].values
            assert funding_mock.await_count
        else:
            assert available_keys == {(pair, "1m", ctype)}
            funding_mock.assert_not_awaited()


def test_parsed_fills_for_one_order(default_conf_usdt, monkeypatch):
    m = market(BTC_PERP)
    cfg = simulation_config(default_conf_usdt, BTC_PERP)

    def fill(order_id, trade_id, quantity):
        return {
            "instrument_name": m["id"],
            "trade_id": trade_id,
            "trade_seq": 10,
            "order_id": order_id,
            "direction": "buy",
            "timestamp": EPOCH,
            "price": PRICE,
            "amount": quantity,
            "fee_currency": "USDC",
            "fee": quantity * PRICE * 0.001,
            "liquidity": "M",
        }

    with offline_exchange(cfg, [m]) as ex, monkeypatch.context() as mp:
        fake = Mock(
            return_value={
                "result": {
                    "trades": [
                        fill("a", "1", 0.0001),
                        fill("a", "2", 0.0003),
                        fill("other", "3", 1),
                    ]
                }
            }
        )
        mp.setattr(ex._api, "privateGetGetUserTradesByInstrumentAndTime", fake)
        mp.setattr(ex._api, "privateGetGetUserTradesByOrder", fake)
        mp.setitem(ex._config, "dry_run", False)
        fills = ex.get_trades_for_order("a", BTC_PERP, datetime.fromtimestamp(EPOCH / 1000, UTC))
        assert [o["order"] for o in fills] == ["a", "a"]
        assert sum(o["amount"] for o in fills) == pytest.approx(0.0004)
        assert sum(o["cost"] for o in fills) == pytest.approx(24)
        assert all(o["fee"]["currency"] == "USDC" for o in fills)
        assert sum(o["fee"]["cost"] for o in fills) == pytest.approx(0.024)
        fake.assert_called_once()


@pytest.mark.parametrize(
    ("limit", "price", "bound", "threshold"),
    [
        ("limit", 60004, "min", 60.003),
        ("limit", 60006, "max", 60.007),
        ("stop_limit", 60004, "max", 60.005),
        ("stop_limit", 60006, "min", 60.004),
    ],
)
def test_effective_rounded_notional_controls_rejection(
    default_conf_usdt, monkeypatch, limit, price, bound, threshold
):
    from freqtrade.exceptions import InvalidOrderException

    m = market(BTC_PERP, price_tick=10)
    m["limits"]["cost"][bound] = threshold
    side = "buy" if bound == "min" else "sell"
    with offline_exchange(simulation_config(default_conf_usdt, BTC_PERP), [m]) as ex:
        spy = Mock(side_effect=AssertionError("Order must be rejected before dry placement."))
        monkeypatch.setattr(ex, "create_dry_run_order", spy)
        with pytest.raises(InvalidOrderException, match="cost"):
            if limit == "limit":
                ex.create_order(
                    pair=BTC_PERP,
                    amount=0.001,
                    ordertype="limit",
                    side=side,
                    leverage=1,
                    rate=price,
                )
            else:
                ex.create_stoploss(
                    BTC_PERP,
                    0.001,
                    price,
                    {"stoploss": "limit", "stoploss_on_exchange_limit_ratio": 1.0},
                    side,
                    1,
                )
        spy.assert_not_called()


@pytest.mark.parametrize(
    ("indexes", "listing", "warn"),
    [
        ([1, 2], None, True),
        ([0, 1], None, True),
        ([1, 2], EPOCH + 1, False),
        ([0, 2], None, True),
    ],
)
def test_incomplete_native_candles_diagnosed(
    default_conf_usdt, monkeypatch, caplog, indexes, listing, warn
):
    m = market(BTC_SPOT)
    m["info"]["creation_timestamp"] = listing
    with offline_exchange(simulation_config(default_conf_usdt, BTC_SPOT), [m]) as ex:
        candles = {
            "ticks": [EPOCH + i * MINUTE for i in indexes],
            "status": "ok",
            **{
                k: [v] * len(indexes)
                for k, v in {
                    "open": PRICE,
                    "high": PRICE + 1,
                    "low": PRICE - 1,
                    "close": PRICE,
                    "volume": 1.2,
                }.items()
            },
        }
        monkeypatch.setattr(
            ex._api_async,
            "publicGetGetTradingviewChartData",
            AsyncMock(return_value={"result": candles}),
        )
        frame = ex.get_historic_ohlcv(
            BTC_SPOT, "1m", EPOCH, CandleType.SPOT, until_ms=EPOCH + 3 * MINUTE
        )
        assert frame.date.tolist() == [
            pd.Timestamp(EPOCH + i * MINUTE, unit="ms", tz="UTC") for i in indexes
        ]
        assert ("gaps not filled" in caplog.text) is warn


def test_stop_missing_trigger_not_blindly_replaced(default_conf_usdt, caplog):
    with offline_exchange(simulation_config(default_conf_usdt, BTC_PERP), [market(BTC_PERP)]) as ex:
        stop = ex._order_contracts_to_amount(
            ex._api.parse_order(
                raw_order("no-trigger", "BTC_USDC-PERPETUAL", order_type="stop_limit")
            )
        )
        assert stop.get("triggerPrice") is None and not ex.stoploss_adjust(59000, stop, "sell")
        assert "not replacing" in caplog.text


@pytest.mark.parametrize("pair", [BTC_SPOT, BTC_PERP])
def test_native_trade_pagination_keeps_equal_timestamps_and_amounts(
    default_conf_usdt, monkeypatch, pair
):
    from freqtrade.data.converter.trade_converter import trades_list_to_df, trades_to_ohlcv

    m = market(pair)
    with offline_exchange(simulation_config(default_conf_usdt, pair), [m]) as ex:

        def tick(i):
            return {
                "instrument_name": m["id"],
                "direction": "buy",
                "amount": 0.001,
                "timestamp": EPOCH + i // 2,
                "trade_seq": i,
                "trade_id": str(i),
                "price": PRICE + i,
            }

        all_trades = [tick(i) for i in range(1005)]

        def generate(params):
            assert params["instrument_name"] == m["id"] and params["count"] == 1000
            assert params["sorting"] == "asc" and params["end_timestamp"] == EPOCH + 1000
            return {
                "result": {
                    "trades": [
                        t for t in all_trades if t["timestamp"] >= params["start_timestamp"]
                    ][:1000]
                }
            }

        pages = AsyncMock(side_effect=generate)
        monkeypatch.setattr(ex._api_async, "publicGetGetLastTradesByInstrumentAndTime", pages)
        symbol, rows = ex.get_historic_trades(pair, EPOCH, EPOCH + 1000)
        assert symbol == pair and pages.await_count == 2
        assert [a.args[0]["start_timestamp"] for a in pages.await_args_list] == [EPOCH, EPOCH + 499]
        df = trades_list_to_df(rows)
        assert len(df) == 1005 and df.id.nunique() == 1005
        assert (df.amount == 0.001).all() and df.timestamp.is_monotonic_increasing
        candles = trades_to_ohlcv(df, "1m")
        assert len(candles) == 1 and candles.iloc[0].volume == pytest.approx(1.005)
        assert candles.iloc[0].high == PRICE + 1004 and candles.iloc[0].low == PRICE
        # A complete page all at the cursor cannot prove all IDs were obtained.
        for t in all_trades:
            t["timestamp"] = EPOCH
        with pytest.raises(OperationalException, match="cannot prove coverage"):
            ex.get_historic_trades(pair, EPOCH, EPOCH + 1000)


def test_tickers_group_by_quote_kind_and_preserve_missing_fields(default_conf_usdt, monkeypatch):
    listed = [
        market(BTC_SPOT),
        market("BTC/USDC", routed=True),
        market("ETH/USDC", routed=True),
        market(BTC_PERP),
    ]
    with offline_exchange(simulation_config(default_conf_usdt, BTC_SPOT), listed) as ex:

        def response(q):
            rows = []
            for m in listed:
                if m["quote"] != q["currency"] or m["info"]["kind"] != q["kind"]:
                    continue
                row = {
                    "instrument_name": m["id"],
                    "base_currency": m["base"],
                    "quote_currency": m["quote"],
                    "last": PRICE,
                    "bid_price": PRICE - 1,
                    "ask_price": PRICE + 1,
                }
                if not m["info"]["is_csr"]:
                    row["volume_notional"] = 12_345
                rows.append(row)
            return {"result": rows}

        calls = Mock(side_effect=response)
        monkeypatch.setattr(ex._api, "publicGetGetBookSummaryByCurrency", calls)
        symbols = ["BTC/USDT", "BTC/USDC", "ETH/USDC"]
        tickers = ex.get_tickers(symbols, cached=True)
        assert set(tickers) == set(symbols)
        assert (
            tickers[BTC_SPOT]["quoteVolume"] == 12345 and tickers["BTC/USDC"]["quoteVolume"] is None
        )
        assert all(t["percentage"] is None and t["bid"] < t["ask"] for t in tickers.values())
        assert ex.get_tickers(["ETH/USDC"], cached=True).keys() == {"ETH/USDC"}
        assert calls.call_count == 2
        assert {x.args[0]["currency"] for x in calls.call_args_list} == {"USDT", "USDC"}
        assert set(ex.get_tickers([BTC_PERP], cached=True, market_type=TradingMode.FUTURES)) == {
            BTC_PERP
        }
        assert calls.call_args.args[0] == {"currency": "USDC", "kind": "future"}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing", "same", "conflict", "omitted"])
async def test_hourly_coverage_missing_and_duplicate(default_conf_usdt, monkeypatch, caplog, case):
    records = raw_rates(3)
    if case == "omitted":
        del records[0]["interest_1h"]
    if case in ("same", "conflict"):
        records.insert(
            1,
            {
                **records[0],
                "interest_1h": "0.001" if case == "conflict" else records[0]["interest_1h"],
            },
        )
    elif case == "missing":
        records.pop(1)
    with offline_exchange(simulation_config(default_conf_usdt, BTC_PERP), [market(BTC_PERP)]) as ex:
        monkeypatch.setattr(
            ex._api_async,
            "publicGetGetFundingRateHistory",
            AsyncMock(return_value={"result": records}),
        )
        if case in ("conflict", "omitted"):
            with pytest.raises(OperationalException, match=r"funding|interest_1h"):
                await ex._fetch_funding_rate_history(BTC_PERP, "1h", 3, EPOCH)
        else:
            rows = await ex._fetch_funding_rate_history(BTC_PERP, "1h", 3, EPOCH)
            want = raw_rates(3)
            if case == "missing":
                want.pop(1)
                assert "Incomplete hourly funding" in caplog.text
            assert rows == [[r["timestamp"], float(r["interest_1h"])] for r in want]


@pytest.mark.parametrize(
    "fee,cap,amount,stake,expected",
    [
        (None, 10, 0.001, 20, None),
        (1.1, 10, 0.001, 20, None),
        (0, 10, 0, 20, None),
        (0, 10, 0.001, 60, None),
        (0, None, 0.001, 20, 80000),
    ],
)
def test_liquidation_missing_invalid_and_nonpositive(
    default_conf_usdt, fee, cap, amount, stake, expected
):
    m = market(BTC_PERP, max_leverage=cap)
    m["taker"] = fee
    cfg = simulation_config(default_conf_usdt, BTC_PERP)
    cfg.pop("fee", None)
    with offline_exchange(cfg, [m]) as ex:
        result = ex.dry_run_liquidation_price(BTC_PERP, PRICE, False, amount, stake, 3, 987, [])
        if expected is None:
            assert result is None
        else:
            # Unavailable cap falls back to 1x for the approximate maintenance rate.
            assert result == expected


@pytest.mark.parametrize("phase_hours", [0, 2], ids=["utc-grid", "venue-23-02-05"])
@pytest.mark.parametrize("omitted", [None, 1], ids=["complete", "gap"])
def test_native_chart_phase_survives_feather_and_backtest_loader(
    default_conf_usdt, monkeypatch, tmp_path, caplog, phase_hours, omitted
):
    # Synthetic OHLCV with the observed native 3h phase, not historical prices.
    first = EPOCH + (21 + phase_hours) * HOUR
    step = 3 * HOUR
    end = first + 3 * step + HOUR
    ts = [first + n * step for n in range(4) if n != omitted]
    chart = {
        "status": "ok",
        "ticks": ts,
        "open": [60000 + i for i in range(len(ts))],
        "high": [60002 + i for i in range(len(ts))],
        "low": [59998 + i for i in range(len(ts))],
        "close": [60001 + i for i in range(len(ts))],
        "volume": [1 + i for i in range(len(ts))],
    }
    cfg = simulation_config(default_conf_usdt, BTC_SPOT)
    with offline_exchange(cfg, [market(BTC_SPOT)]) as ex:
        reply = AsyncMock(return_value={"result": chart})
        monkeypatch.setattr(ex._api_async, "publicGetGetTradingviewChartData", reply)
        downloaded = ex.get_historic_ohlcv(
            BTC_SPOT, "3h", first - HOUR, CandleType.SPOT, until_ms=end
        )
        observed = [pd.Timestamp(t, unit="ms", tz="UTC") for t in ts[:-1]]
        assert downloaded["date"].tolist() == observed
        assert ("gaps not filled" in caplog.text) is (omitted is not None)
        assert reply.await_args.args[0]["resolution"] == "180"
        handler = get_datahandler(tmp_path, "feather")
        handler.ohlcv_store(BTC_SPOT, "3h", downloaded, CandleType.SPOT)
        raw = load_pair_history(
            BTC_SPOT,
            "3h",
            tmp_path,
            data_format="feather",
            candle_type=CandleType.SPOT,
            fill_up_missing=False,
        )
        pd.testing.assert_frame_equal(raw, downloaded)
        # The default loader used by Backtesting can fill missing candles, but cannot relabel data.
        default = load_pair_history(
            BTC_SPOT, "3h", tmp_path, data_format="feather", candle_type=CandleType.SPOT
        )
        assert default["date"].tolist() == [
            pd.Timestamp(first + i * step, unit="ms", tz="UTC") for i in range(3)
        ]
        pd.testing.assert_frame_equal(
            default[default.volume > 0].reset_index(drop=True), downloaded
        )
        if omitted is not None:
            assert default.volume.tolist() == [1, 0, 2]


def test_mixed_native_phase_is_refused(default_conf_usdt, monkeypatch):
    first = EPOCH + 23 * HOUR
    ticks = [first, first + 3 * HOUR, first + 7 * HOUR]
    chart = {
        "status": "ok",
        "ticks": ticks,
        **{
            k: [v] * 3
            for k, v in {
                "open": PRICE,
                "high": PRICE + 1,
                "low": PRICE - 1,
                "close": PRICE,
                "volume": 0.2,
            }.items()
        },
    }
    with offline_exchange(simulation_config(default_conf_usdt, BTC_SPOT), [market(BTC_SPOT)]) as ex:
        monkeypatch.setattr(
            ex._api_async,
            "publicGetGetTradingviewChartData",
            AsyncMock(return_value={"result": chart}),
        )
        with pytest.raises(OperationalException):
            ex.get_historic_ohlcv(
                BTC_SPOT, "3h", first, CandleType.SPOT, until_ms=first + 12 * HOUR
            )


@pytest.mark.parametrize(
    ("minutes", "expected_hours"),
    [
        ([21 * 60, 24 * 60, 27 * 60], [21, 24, 27]),
        ([23 * 60, 26 * 60 + 1, 29 * 60], [21, 24, 27]),
    ],
)
def test_non_deribit_default_converter_canonical_and_mixed_controls(minutes, expected_hours):
    from freqtrade.data.converter import ohlcv_to_dataframe

    raw = [[EPOCH + i * MINUTE, 100.0, 102.0, 98.0, 101.0, 1.0] for i in minutes]
    frame = ohlcv_to_dataframe(raw, "3h", "CONTROL/BTC", fill_missing=True, drop_incomplete=False)
    assert frame.date.tolist() == [
        pd.Timestamp(EPOCH + i * HOUR, unit="ms", tz="UTC") for i in expected_hours
    ]
    assert frame.volume.tolist() == [1.0, 1.0, 1.0]


def test_native_offset_refresh_never_exposes_preclose_bar(
    default_conf_usdt, monkeypatch, time_machine
):
    first = EPOCH + 20 * HOUR  # 20:00, 23:00, 02:00 native open times.
    key = (BTC_SPOT, "3h", CandleType.SPOT)
    available = [first + 3 * HOUR]
    requests = []

    def tape(params):
        assert params["resolution"] == "180"
        requests.append(params)
        ticks = list(range(first, available[0] + 1, 3 * HOUR))
        return {
            "result": {
                "status": "ok",
                "ticks": ticks,
                **{
                    k: [v] * len(ticks)
                    for k, v in {
                        "open": PRICE,
                        "high": PRICE + 1,
                        "low": PRICE - 1,
                        "close": PRICE,
                        "volume": 1,
                    }.items()
                },
            }
        }

    with offline_exchange(simulation_config(default_conf_usdt, BTC_SPOT), [market(BTC_SPOT)]) as ex:
        monkeypatch.setattr(
            ex._api_async, "publicGetGetTradingviewChartData", AsyncMock(side_effect=tape)
        )

        def read_at(ts):
            time_machine.move_to(datetime.fromtimestamp(ts / 1000, UTC))
            return ex.refresh_latest_ohlcv([key], cache=True)[key].date.tolist()

        def utc(t):
            return pd.Timestamp(t, unit="ms", tz="UTC")

        assert read_at(first + 5 * HOUR) == [utc(first)]
        attempts = len(requests)
        assert read_at(first + 6 * HOUR - 1) == [utc(first)] and len(requests) == attempts
        # The last 23:00 candle is not final until the venue's 02:00 close (plus publication grace).
        after = first + 6 * HOUR + ex._ohlcv_candle_grace_ms("3h") + 1
        assert read_at(after) == [utc(first), utc(first + 3 * HOUR)]
        assert len(requests) == attempts + 1
        # Once the current candle is published, a same-interval poll still exposes no new OHLCV.
        available[0] = first + 6 * HOUR
        assert read_at(after + 1000) == [utc(first), utc(first + 3 * HOUR)]
