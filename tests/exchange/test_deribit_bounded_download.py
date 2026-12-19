"""Prove CCXT wire requests respect an explicit exclusive download end."""

from unittest.mock import AsyncMock

from freqtrade.enums import CandleType
from tests.deribit_helpers import market, offline_exchange
from tests.exchange.test_deribit import EPOCH, HOUR, MINUTE, simulation_config


def test_deribit_chart_pagination_clips_short_final_wire_page(default_conf_usdt, monkeypatch):
    pair = "BTC/USDT"
    expected = [EPOCH + i * MINUTE for i in range(1005)]
    calls = []

    def answer(params):
        calls.append(params)
        valid = [t for t in expected if params["start_timestamp"] < t <= params["end_timestamp"]]
        return {
            "result": {
                "status": "ok",
                "ticks": valid,
                "open": [100.0] * len(valid),
                "high": [101.0] * len(valid),
                "low": [99.0] * len(valid),
                "close": [100.0] * len(valid),
                "volume": [1.0] * len(valid),
            }
        }

    with offline_exchange(simulation_config(default_conf_usdt, pair), [market(pair)]) as ex:
        monkeypatch.setattr(
            ex._api_async, "publicGetGetTradingviewChartData", AsyncMock(side_effect=answer)
        )
        result = ex.get_historic_ohlcv(
            pair, "1m", EPOCH, CandleType.SPOT, until_ms=EPOCH + len(expected) * MINUTE
        )
    assert result["date"].dt.as_unit("ms").astype("int64").tolist() == expected
    assert [(r["start_timestamp"], r["end_timestamp"]) for r in calls] == [
        (EPOCH - 1, EPOCH + 1000 * MINUTE - 1),
        (EPOCH + 1000 * MINUTE - 1, EPOCH + 1005 * MINUTE - 1),
    ]
    assert all(x["resolution"] == "1" and x["instrument_name"] == "BTC_USDT" for x in calls)


def test_deribit_funding_request_clips_end_and_preserves_realized_rate(
    default_conf_usdt, monkeypatch
):
    pair = "BTC/USDC:USDC"
    expected = [EPOCH + i * HOUR for i in range(4)]
    reply = AsyncMock(
        return_value={
            "result": [
                {"timestamp": t, "interest_1h": 0.0001, "interest_8h": 0.002} for t in expected
            ]
        }
    )
    with offline_exchange(simulation_config(default_conf_usdt, pair), [market(pair)]) as ex:
        monkeypatch.setattr(ex._api_async, "publicGetGetFundingRateHistory", reply)
        result = ex.get_historic_ohlcv(
            pair, "1h", EPOCH, CandleType.FUNDING_RATE, until_ms=EPOCH + len(expected) * HOUR
        )
    reply.assert_awaited_once_with(
        {
            "instrument_name": "BTC_USDC-PERPETUAL",
            "start_timestamp": EPOCH - 1,
            "end_timestamp": EPOCH + 4 * HOUR - 1,
        }
    )
    assert result["date"].dt.as_unit("ms").astype("int64").tolist() == expected
    assert result["funding_rate"].tolist() == [0.0001] * len(expected)
