"""Keep a sparse candle series from widening Deribit's known, current price tick."""

import pytest

from freqtrade.data.history.datahandlers import get_datahandler
from freqtrade.enums import CandleType
from freqtrade.exchange import Deribit, Exchange
from freqtrade.optimize.backtesting import Backtesting
from freqtrade.persistence.trade_model import LocalTrade
from tests.deribit_helpers import market, offline_exchange
from tests.optimize.test_deribit_sizing import (
    prepare_engine,
    run_scenario,
    simulation_config,
    synthetic_bars,
)


def _store_bars(cfg, pair, price, later_fine_tick=False):
    tape = synthetic_bars("1h", price=price, count=10)
    tape["high"], tape["low"] = price, price
    if later_fine_tick:
        # Occurs after the planned time exit; it cannot affect earlier Deribit prices.
        tape.loc[9, "high"] = price + 0.0001
    cfg["datadir"].mkdir(parents=True)
    handler = get_datahandler(cfg["datadir"], cfg["dataformat_ohlcv"])
    handler.ohlcv_store(pair, "1h", tape, cfg["candle_type_def"])
    if ":" in pair:
        funding = tape[["date"]].copy()
        funding["funding_rate"] = 0.0
        handler.ohlcv_store(pair, "1h", funding, CandleType.FUNDING_RATE)


@pytest.mark.parametrize(("side", "expected_stop"), [("long", 0.1576), ("short", 0.1584)])
def test_deribit_flat_candles_keep_listed_tick_at_leveraged_stop(
    default_conf_usdt, monkeypatch, tmp_path, side, expected_stop
):
    # JTO_USDC-PERPETUAL: publicly observed .158 last and .0001 tick on 2026-12-19.
    # The repeated flat bars are constructed to exercise the engine, not observed history.
    pair = "JTO/USDC:USDC"
    price = 0.158
    cfg = simulation_config(default_conf_usdt, tmp_path, pair, side, "1h", "leveraged")
    cfg["stoploss"] = -0.009
    _store_bars(cfg, pair, price)
    with offline_exchange(
        cfg, [market(pair, contract_size=0.1, price_tick=0.0001, step=0.1)]
    ) as exchange:
        try:
            engine, data, timerange = prepare_engine(cfg, pair, monkeypatch, exchange)
            results = run_scenario(engine, data, timerange, pair, "market", "market")
            (trade,) = LocalTrade.bt_trades
            assert trade.price_precision == pytest.approx(0.0001)
            assert trade.leverage == 3 and trade.open_rate == pytest.approx(price)
            assert trade.stake_amount == pytest.approx(trade.amount * price / 3)
            assert trade.initial_stop_loss == pytest.approx(expected_stop)
            assert trade.exit_reason == "exit_signal"
            assert trade.close_date_utc == engine.strategylist[0].at(7)
            assert trade.funding_fees == pytest.approx(0.0)
            assert results["final_balance"] == pytest.approx(cfg["dry_run_wallet"])
        finally:
            Backtesting.cleanup()


@pytest.mark.parametrize("later_fine_tick", [False, True])
@pytest.mark.parametrize(
    "exchange_cls", [Deribit, Exchange], ids=["deribit-fixed", "upstream-inferred"]
)
def test_deribit_early_stop_does_not_depend_on_later_candle(
    default_conf_usdt, monkeypatch, tmp_path, exchange_cls, later_fine_tick
):
    pair = "CRV/USDC"
    price = 0.172
    cfg = simulation_config(default_conf_usdt, tmp_path, pair, "long", "1h", "ordinary")
    cfg["stoploss"] = -0.002
    _store_bars(cfg, pair, price, later_fine_tick)
    with offline_exchange(
        cfg, [market(pair, price_tick=0.0001, step=0.01, routed=True)], exchange_cls=exchange_cls
    ) as exchange:
        try:
            engine, data, timerange = prepare_engine(cfg, pair, monkeypatch, exchange)
            run_scenario(engine, data, timerange, pair, "market", "market")
            (trade,) = LocalTrade.bt_trades
            uses_listed_tick = exchange_cls is Deribit or later_fine_tick
            assert trade.price_precision == pytest.approx(0.0001 if uses_listed_tick else 0.001)
            assert trade.initial_stop_loss == pytest.approx(0.1717 if uses_listed_tick else price)
            assert trade.exit_reason == ("exit_signal" if uses_listed_tick else "stop_loss")
            assert trade.close_date_utc == engine.strategylist[0].at(7 if uses_listed_tick else 3)
        finally:
            Backtesting.cleanup()
