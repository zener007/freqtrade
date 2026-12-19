"""Validate collateral against eligible markets, not unrelated quote currency metadata."""

from copy import deepcopy

import pytest

from freqtrade.enums import MarginMode, RunMode, TradingMode
from freqtrade.exceptions import ConfigurationError, OperationalException
from freqtrade.exchange import Deribit
from tests.deribit_helpers import market, offline_exchange


_MARKETS = [
    market("BTC/USDC"),
    market("BTC/USDT"),
    market("BTC/USDE"),
    market("BTC/USDC:USDC"),
    market("BTC/USD:BTC"),
]


def _config(conf, mode):
    cfg = deepcopy(conf)
    cfg["dry_run"] = True
    cfg["runmode"] = RunMode.DRY_RUN
    cfg["trading_mode"] = mode
    cfg["margin_mode"] = MarginMode.ISOLATED if mode == TradingMode.FUTURES else MarginMode.NONE
    cfg["exchange"] = {"name": "deribit", "enable_ws": False}
    return cfg


@pytest.mark.parametrize(
    ("mode", "currency", "accept"),
    [
        (TradingMode.SPOT, "USDC", True),
        (TradingMode.SPOT, "USDT", True),
        (TradingMode.SPOT, "USDE", False),
        (TradingMode.SPOT, "USD", False),
        (TradingMode.FUTURES, "USDC", True),
        (TradingMode.FUTURES, "USDT", False),
        (TradingMode.FUTURES, "USDE", False),
        (TradingMode.FUTURES, "USD", False),
    ],
)
def test_stake_validation_depends_on_tradable_mode(default_conf_usdt, mode, currency, accept):
    with offline_exchange(_config(default_conf_usdt, mode), _MARKETS) as exchange:
        if accept:
            exchange.validate_stakecurrency(currency)
        else:
            with pytest.raises(ConfigurationError, match=r"No active.*market"):
                exchange.validate_stakecurrency(currency)


def test_stake_validation_reads_new_tradable_listings(default_conf_usdt):
    future_usdt = market("ETH/USDT:USDT")
    with offline_exchange(
        _config(default_conf_usdt, TradingMode.FUTURES), [*_MARKETS, future_usdt]
    ) as exchange:
        exchange.validate_stakecurrency("USDT")


def test_utility_client_with_no_markets_still_constructs_and_reports_original_error(
    default_conf_usdt,
):
    cfg = _config(default_conf_usdt, TradingMode.SPOT)
    cfg.update(runmode=RunMode.UTIL_EXCHANGE, stake_currency="USDE")
    exchange = Deribit(cfg, validate=False)
    try:
        assert not exchange._markets
        with pytest.raises(OperationalException, match="Could not load markets"):
            exchange.validate_stakecurrency("USDE")
    finally:
        exchange.close()
