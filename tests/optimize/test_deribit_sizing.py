"""Deterministic, file-backed Deribit simulations. Never use a live exchange client."""

from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
from itertools import product

import pandas as pd
import pytest

from freqtrade.data.history.datahandlers import get_datahandler
from freqtrade.enums import CandleType, MarginMode, RunMode, TradingMode
from freqtrade.exceptions import ConfigurationError
from freqtrade.exchange import timeframe_to_seconds
from freqtrade.optimize.backtesting import Backtesting
from freqtrade.persistence.trade_model import LocalTrade
from freqtrade.resolvers import StrategyResolver
from freqtrade.strategy import IStrategy
from tests.deribit_helpers import expected_base, market, offline_exchange
from tests.deribit_replay import (
    START,
    audit,
    core_manifest,
    derive_four_hours,
    expected_candle_hash,
    record_roundtrip,
    synthetic_bars,
)


# Driver parameters are separate from the independently enumerated expected ledger.
INTERVALS = ["1m", "3m", "5m", "10m", "15m", "30m", "1h", "2h", "3h", "4h", "6h", "12h", "1d"]
PAIRS = [
    *((asset + "/USDC", "long") for asset in ("BTC", "ETH", "SOL", "XRP")),
    ("BTC/USDT", "long"),
    *(
        (asset + "/USDC:USDC", side)
        for asset, side in product(("BTC", "ETH", "SOL", "XRP"), ("long", "short"))
    ),
]


class SignalClock(IStrategy):
    """One entry signal at t=2, exit signal at t=6. Both use only current UTC bar time."""

    timeframe = "5m"
    startup_candle_count = 1
    stoploss = -0.1
    minimal_roi = {}
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    def __init__(self, config):
        super().__init__(config)
        self.can_short = config["trading_mode"] == TradingMode.FUTURES
        self.entry_attempts = []

    def at(self, index):
        return pd.Timestamp(START) + pd.Timedelta(
            seconds=index * timeframe_to_seconds(self.timeframe)
        )

    def populate_indicators(self, dataframe, metadata):
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        direction = self.config["replay_direction"]
        dataframe.loc[dataframe["date"] == self.at(2), "enter_" + direction] = 1
        return dataframe

    def populate_exit_trend(self, dataframe, metadata):
        direction = self.config["replay_direction"]
        dataframe.loc[dataframe["date"] == self.at(6), "exit_" + direction] = 1
        return dataframe

    def leverage(self, max_leverage, **kwargs):
        return min(self.config["replay_leverage"], max_leverage)

    def confirm_trade_entry(
        self, pair, order_type, amount, rate, time_in_force, current_time, **kwargs
    ):
        self.entry_attempts.append((current_time, order_type, amount, rate))
        return True

    def custom_entry_price(self, proposed_rate, side, **kwargs):
        if self.config["replay_scenario"] == "no-fill":
            return proposed_rate * (1.01 if side == "short" else 0.99)
        return proposed_rate

    def adjust_trade_position(self, trade, current_time, **kwargs):
        if current_time == self.at(5) and trade.nr_of_successful_exits == 0:
            return -0.4 * trade.stake_amount, "partial-40pct"
        return None


def simulation_config(default_conf, tmp_path, pair, side, tf, scenario):
    config = deepcopy(default_conf)
    swap = ":" in pair
    config.update(
        exchange={
            "name": "deribit",
            "pair_whitelist": [pair],
            "pair_blacklist": [],
            "enable_ws": False,
        },
        pairlists=[{"method": "StaticPairList"}],
        strategy="SignalClock",
        trading_mode=TradingMode.FUTURES if swap else TradingMode.SPOT,
        margin_mode=MarginMode.ISOLATED if swap else MarginMode.NONE,
        dry_run=True,
        db_url="sqlite://",
        dry_run_wallet=1000.0,
        stake_amount=60.0,
        stake_currency=pair.split("/")[1].split(":")[0],
        max_open_trades=1,
        fee=0.0,
        stoploss=-0.01 if scenario == "stop" else -0.1,
        minimal_roi={"0": 0.01} if scenario == "roi" else {},
        datadir=tmp_path / "prices",
        user_data_dir=tmp_path / "user",
        runmode=RunMode.BACKTEST,
        backtest_cache="none",
        timeframe=tf,
        candle_type_def=CandleType.FUTURES if swap else CandleType.SPOT,
        startup_candle_count=1,
        entry_pricing={"price_side": "other", "use_order_book": True},
        exit_pricing={"price_side": "other", "use_order_book": True},
        order_types={
            "entry": "limit",
            "exit": "limit",
            "stoploss": "market",
            "stoploss_on_exchange": False,
        },
        position_adjustment_enable=scenario == "partial",
        replay_leverage=3.0 if scenario == "leveraged" else 1.0,
        replay_scenario=scenario,
        replay_direction=side,
        unfilledtimeout={"entry": 2, "exit": 2, "unit": "minutes"},
    )
    if scenario == "leveraged":
        config["stake_amount"] = 20.0
    if scenario == "historical-rounding":
        config["stake_amount"] = 75.5496
    if scenario == "off-step":
        config["stake_amount"] = 50.0
    config.pop("telegram", None)
    config["user_data_dir"].mkdir(parents=True)
    return config


def store_replay(config, pair):
    tf = config["timeframe"]
    bars = synthetic_bars(tf)
    scenario = config["replay_scenario"]
    side = config["replay_direction"]
    if scenario in ("roi", "stop"):
        rising = (side == "short") == (scenario == "stop")
        bars.loc[5, "high" if rising else "low"] = 61500.0 if rising else 58500.0
    config["datadir"].mkdir(parents=True, exist_ok=True)
    handler = get_datahandler(config["datadir"], config["dataformat_ohlcv"])
    handler.ohlcv_store(pair, tf, bars, config["candle_type_def"])
    if config["trading_mode"] == TradingMode.FUTURES:
        hours = int((bars.iloc[-1].date - bars.iloc[0].date).total_seconds() // 3600) + 1
        # Include a bracketing observation on sub-hour replays; fee calculation
        # includes only timestamps inside each actual holding period.
        hourly = synthetic_bars("1h", count=max(2, hours))
        if tf != "1h":
            handler.ohlcv_store(pair, "1h", hourly, CandleType.FUTURES)
        # Use the clone's actual (date, funding_rate) storage schema. Raw API
        # interest_1h vs interest_8h translation is exercised by the adapter tests.
        rates = hourly.loc[:, ["date"]].copy()
        rates["funding_rate"] = 0.0
        if scenario == "funding":
            rates.loc[5, "funding_rate"] = 0.0001
        handler.ohlcv_store(pair, "1h", rates, CandleType.FUNDING_RATE)
    return sha256(bars.to_csv(index=False).encode()).hexdigest()


def prepare_engine(config, pair, monkeypatch, exchange):
    # Inject only selection of the local test strategy, retaining the real
    # resolver's validation, config overrides, indicator and signal machinery.
    monkeypatch.setattr(
        StrategyResolver,
        "_load_strategy",
        staticmethod(
            lambda strategy_name, *, config, extra_dir: StrategyResolver.validate_strategy(
                SignalClock(config)
            )
        ),
    )
    if config["timeframe"] == "4h":
        with pytest.raises(ConfigurationError, match="Invalid timeframe"):
            exchange.validate_timeframes("4h")
    else:
        exchange.validate_timeframes(config["timeframe"])
    engine = Backtesting(config, exchange=exchange)
    data, timerange = engine.load_bt_data()
    assert set(data) == {pair}
    assert len(data[pair]) >= 9
    if config["trading_mode"] == TradingMode.FUTURES:
        assert engine.funding_fee_timeframe_secs == 3600
        assert engine.exchange.get_option("mark_ohlcv_price") == "futures"
        assert not engine.futures_data[pair].empty
    else:
        assert not engine.futures_data
    return engine, data, timerange


def run_scenario(engine, data, timerange, pair, entry, exit_type):
    strategy = engine.strategylist[0]
    strategy.order_types = dict(strategy.order_types, entry=entry, exit=exit_type)
    strategy.config["order_types"] = dict(strategy.order_types)
    strategy.entry_attempts.clear()
    engine.backtest_one_strategy(strategy, {pair: data[pair].copy()}, timerange)
    results = engine.all_bt_content[strategy.get_strategy_name()]
    assert strategy.entry_attempts and strategy.entry_attempts[0][0] == strategy.at(3)
    return results


def check_closed(config, strategy, pair, results, entry, exit_type, scenario):
    assert len(results["results"]) == 1
    (trade,) = LocalTrade.bt_trades
    assert not trade.is_open and not LocalTrade.bt_trades_open
    side = config["replay_direction"]
    assert trade.pair == pair and trade.is_short == (side == "short")
    assert trade.timeframe == timeframe_to_seconds(config["timeframe"]) // 60
    assert trade.open_date_utc == strategy.at(3)
    assert trade.exit_reason == {"stop": "stop_loss", "roi": "roi"}.get(scenario, "exit_signal")
    assert trade.close_date_utc == strategy.at(5 if scenario in ("stop", "roi") else 7)
    price, stake, leverage = (
        Decimal(60000),
        Decimal(str(config["stake_amount"])),
        Decimal(str(config["replay_leverage"])),
    )
    quantity = expected_base(str(stake * leverage / price), "0.0001")
    if scenario == "historical-rounding":
        assert stake / price == Decimal(".00125916") and quantity == Decimal(".0012")
    assert Decimal(str(trade.leverage)) == leverage
    assert trade.contract_size == 1
    orders = trade.orders
    assert all(not order.ft_is_open and order.status == "closed" for order in orders)
    assert [order.order_type for order in orders] == [entry] + [exit_type] * (len(orders) - 1)
    assert orders[0].side == ("sell" if trade.is_short else "buy")
    assert all(order.side != orders[0].side for order in orders[1:])
    amounts = [Decimal(str(order.safe_filled)) for order in orders]
    expected = (
        [quantity, quantity]
        if scenario != "partial"
        else [quantity, Decimal("0.0004"), Decimal("0.0006")]
    )
    assert amounts == expected
    assert sum(amounts[1:]) == amounts[0]
    assert [Decimal(str(order.amount)) for order in orders] == expected
    funding = (0.006 if trade.is_short else -0.006) if scenario == "funding" else 0.0
    assert trade.funding_fees == pytest.approx(funding, abs=1e-10)
    cash_flow = sum(
        (1 if ox.side == "sell" else -1) * ox.safe_filled * ox.safe_price for ox in orders
    )
    expected_profit = cash_flow + funding
    assert trade.close_profit_abs == pytest.approx(expected_profit, abs=1e-7)
    assert results["final_balance"] == pytest.approx(1000.0 + expected_profit, abs=1e-7)
    return trade, str(quantity)


def exercise(config, pair, monkeypatch, pairs, *, record=False):
    scenario = config["replay_scenario"]
    m = market(
        pair,
        step=0.0001,
        minimum=0.0001,
        routed=pair.endswith("/USDC"),
        contract_size=0.0001 if ":" in pair else None,
        price_tick=0.1,
        max_leverage=10,
    )
    # The exchange has no native 4h endpoint. Supply local bars directly to the
    # engine; validate native 1h during construction and never request 4h.
    ex_config = deepcopy(config)
    if ex_config["timeframe"] == "4h":
        ex_config["timeframe"] = "1h"
    digest = store_replay(config, pair)
    with offline_exchange(ex_config, [m]) as exchange:
        assert type(exchange).__name__ == "Deribit"
        engine, data, timerange = prepare_engine(config, pair, monkeypatch, exchange)
        for entry, exit_type in pairs:
            results = run_scenario(engine, data, timerange, pair, entry, exit_type)
            if scenario == "no-fill":
                assert results["results"].empty
                assert results["timedout_entry_orders"] == 1
                assert results["final_balance"] == 1000.0
                continue
            trade, qty = check_closed(
                config, engine.strategylist[0], pair, results, entry, exit_type, scenario
            )
            if record:
                record_roundtrip(
                    "backtest",
                    pair,
                    config["replay_direction"],
                    config["timeframe"],
                    entry,
                    exit_type,
                    route="linear"
                    if ":" in pair
                    else "routed"
                    if pair.endswith("/USDC")
                    else "native",
                    stake=config["stake_amount"],
                    leverage=trade.leverage,
                    price=trade.open_rate,
                    step=m["precision"]["amount"],
                    raw_multiplier=m.get("contractSize"),
                    expected_quantity=qty,
                    filled_quantity=[str(ox.safe_filled) for ox in trade.orders],
                    leg_sides=[ox.side for ox in trade.orders],
                    remaining_exposure=0,
                    payload_quantity=None,
                    realized_pnl=trade.close_profit_abs,
                    wallet=results["final_balance"],
                    executed_entry=trade.orders[0].order_type,
                    executed_exit=trade.orders[-1].order_type,
                    exit_reason=trade.exit_reason,
                    candle_sha256=digest,
                    simulation_fee=config["fee"],
                )


@pytest.mark.parametrize("tf", INTERVALS)
@pytest.mark.parametrize(("pair", "side"), PAIRS)
def test_deribit_backtest_matrix(default_conf, tmp_path, monkeypatch, pair, side, tf):
    config = simulation_config(default_conf, tmp_path, pair, side, tf, "ordinary")
    exercise(config, pair, monkeypatch, product(("market", "limit"), repeat=2), record=True)


@pytest.mark.parametrize(
    ("pair", "side"), [("BTC/USDT", "long"), ("BTC/USDC:USDC", "long"), ("BTC/USDC:USDC", "short")]
)
@pytest.mark.parametrize(
    "scenario", ("stop", "roi", "partial", "no-fill", "off-step", "historical-rounding")
)
def test_deribit_sizing_scenarios(default_conf, tmp_path, monkeypatch, pair, side, scenario):
    config = simulation_config(default_conf, tmp_path, pair, side, "1h", scenario)
    exercise(config, pair, monkeypatch, [("limit", "market")])


@pytest.mark.parametrize("side", ["short", "long"])
@pytest.mark.parametrize("scenario", ["leveraged", "funding"])
def test_deribit_future_economics(default_conf, tmp_path, monkeypatch, side, scenario):
    pair = "BTC/USDC:USDC"
    config = simulation_config(default_conf, tmp_path, pair, side, "1h", scenario)
    exercise(config, pair, monkeypatch, [("market", "limit")])


def test_closed_four_hour_window():
    hourly = synthetic_bars("1h", count=12)
    hourly.loc[:, "open"] = list(range(12))
    hourly["high"] = hourly.open + 2
    hourly["low"] = hourly.open - 1
    hourly["close"] = hourly.open + 1
    hourly["volume"] = 2.0
    hourly["date"] -= pd.Timedelta(hours=2)  # crosses midnight
    cutoff = hourly.iloc[-1].date + pd.Timedelta(minutes=59)
    out = derive_four_hours(hourly, asof=cutoff)
    assert out.date.tolist() == [pd.Timestamp(START), pd.Timestamp(START) + pd.Timedelta(hours=4)]
    assert list(out.iloc[0][["open", "high", "low", "close", "volume"]]) == [2, 7, 1, 6, 8]
    at_close = hourly.iloc[5].date + pd.Timedelta(hours=1)
    assert len(derive_four_hours(hourly, asof=at_close)) == 1
    # A duplicated future bar must not leak into an earlier decision.
    earlier = derive_four_hours(pd.concat([hourly, hourly.iloc[-1:]]), asof=at_close)
    pd.testing.assert_frame_equal(earlier, derive_four_hours(hourly, asof=at_close))
    assert derive_four_hours(hourly, asof=at_close - pd.Timedelta(microseconds=1)).empty
    with pytest.raises(ValueError, match="gap"):
        derive_four_hours(hourly.drop(index=4), asof=cutoff)
    with pytest.raises(ValueError, match="unique"):
        derive_four_hours(pd.concat([hourly.iloc[:5], hourly.iloc[4:]]), asof=cutoff)


def _dummy_observation(row):
    """Artificial audit control; never written to evidence."""
    pair, side = row["pair"], row["direction"]
    return dict(
        row,
        result="PASS",
        route="linear" if ":" in pair else ("routed" if pair.endswith("/USDC") else "native"),
        stake=60,
        leverage=1,
        price=60000,
        step=0.0001,
        raw_multiplier=0.0001 if ":" in pair else 1,
        expected_quantity=".001",
        filled_quantity=[".001", ".001"],
        remaining_exposure=0,
        executed_entry=row["entry"],
        executed_exit=row["exit"],
        exit_reason="exit_signal",
        wallet=1000,
        realized_pnl=0,
        leg_sides=["buy", "sell"] if side == "long" else ["sell", "buy"],
        candle_sha256=expected_candle_hash(row["timeframe"], row["layer"]),
        evidence_location=f"observed-{row['layer']}-42.jsonl",
    )


def test_core_manifest_detects_missing_and_duplicate():
    required = list(core_manifest(("backtest",)))
    observations = list(map(_dummy_observation, required))
    assert len({r["case_id"] for r in required}) == 676
    assert len(list(core_manifest())) == 4056
    assert audit(observations, ["backtest"])["complete"]
    corrupt = audit(observations[1:] + [observations[-1]], ["backtest"])
    assert not corrupt["complete"] and corrupt["missing"] == [required[0]["case_id"]]
    assert corrupt["duplicates"] == [required[-1]["case_id"]]


@pytest.mark.parametrize(
    "override",
    [
        {"pair": "BTC/USDT"},
        {"direction": "short"},
        {"timeframe": "4h"},
        {"route": "native"},
        {"filled_quantity": [".001"]},
        {"leg_sides": ["sell", "buy"]},
        {"candle_sha256": "wrong"},
        {"source_file_matches": False},
        {"wallet": 999.0},
    ],
)
def test_audit_rejects_mislabeled_or_incomplete_evidence(override):
    row = _dummy_observation(next(core_manifest(["backtest"])))  # BTC/USDC long, 1m routed
    assert audit([row], ["backtest"])["unsuccessful"] == []
    assert audit([dict(row, **override)], ["backtest"])["unsuccessful"] == [row["case_id"]]


def test_audit_rejects_coin_contract_unit_mismatch():
    row = _dummy_observation(next(core_manifest(["request"])))
    payload = {"amount": ".001", "instrument_name": "BTC_USDC", "type": "market"}
    row.update(payload_quantity=[".001", ".001"], payloads=[dict(payload), dict(payload)])
    assert audit([row], ["request"])["unsuccessful"] == []
    for override in (
        {"payload_quantity": ["10", "10"]},
        {"payloads": [dict(payload, instrument_name="ETH_USDC"), dict(payload)]},
    ):
        assert audit([dict(row, **override)], ["request"])["unsuccessful"] == [row["case_id"]]


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize(
    ("scenario", "paid_hours", "expected_by_order"),
    [
        ("partial", [5, 6], [0.0, 0.006, 0.0036]),
        ("partial", [5], [0.0, 0.006, 0.0]),
        ("ordinary", [3], [0.0, 0.0]),
        ("ordinary", [7], [0.0, 0.006]),
    ],
    ids=["reduced-exposure", "on-partial-close", "on-initial-entry", "on-full-close"],
)
def test_realized_funding_boundaries(
    default_conf, tmp_path, monkeypatch, side, scenario, paid_hours, expected_by_order
):
    """Each completed hour charges pre-fill exposure exactly once, even on a fill timestamp."""
    pair = "BTC/USDC:USDC"
    cfg = simulation_config(default_conf, tmp_path, pair, side, "1h", scenario)
    store_replay(cfg, pair)
    handler = get_datahandler(cfg["datadir"], cfg["dataformat_ohlcv"])
    rates = synthetic_bars("1h")[["date"]].copy()
    rates["funding_rate"] = 0.0
    rates.loc[paid_hours, "funding_rate"] = 0.0001
    handler.ohlcv_store(pair, "1h", rates, CandleType.FUNDING_RATE)
    sign = 1 if side == "short" else -1
    expected_fees = [sign * amount for amount in expected_by_order]
    with offline_exchange(cfg, [market(pair, step=0.0001, minimum=0.0001)]) as exchange:
        engine, data, timerange = prepare_engine(cfg, pair, monkeypatch, exchange)
        results = run_scenario(engine, data, timerange, pair, "market", "market")
        (trade,) = LocalTrade.bt_trades
        assert not trade.is_open and trade.exit_reason == "exit_signal"
        orders = trade.orders
        expected_quantities = [0.001, 0.0004, 0.0006] if scenario == "partial" else [0.001, 0.001]
        assert [o.safe_filled for o in orders] == expected_quantities
        # At t=5 the pre-fill position was 0.001 BTC. Including this timestamp
        # again on 0.0006 BTC at t=6 would add a spurious 0.0036 USDC.
        assert [o.funding_fee or 0.0 for o in orders] == pytest.approx(expected_fees, abs=1e-11)
        assert trade.funding_fees == pytest.approx(sum(expected_fees), abs=1e-11)
        assert results["final_balance"] == pytest.approx(1000 + sum(expected_fees), abs=1e-7)
        t = engine.strategylist[0].at(paid_hours[0])
        assert (
            exchange.calculate_funding_fees(engine.futures_data[pair], 0.001, side == "short", t, t)
            == 0.0
        )
