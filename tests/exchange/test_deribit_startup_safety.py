"""Exercise documented CCXT sandbox switches without starting any network clients."""

from copy import deepcopy
from itertools import product
from urllib.parse import urlparse

import pytest

from freqtrade.enums import RunMode
from freqtrade.exceptions import ConfigurationError
from freqtrade.exchange import Deribit


_CCXT_SECTIONS = ("ccxt_config", "ccxt_sync_config", "ccxt_async_config")


def _dry_config(config):
    cfg = deepcopy(config)
    cfg.update(dry_run=True, runmode=RunMode.DRY_RUN)
    cfg["exchange"] = {"name": "deribit", "enable_ws": False}
    return cfg


@pytest.mark.parametrize(
    ("section", "flag", "level"),
    list(product(("exchange", *_CCXT_SECTIONS), ("sandbox", "testnet"), ("direct", "options"))),
)
def test_deribit_rejects_testnet_before_constructing_clients(
    default_conf_usdt, monkeypatch, section, flag, level
):
    cfg = _dry_config(default_conf_usdt)
    target = cfg["exchange"]
    if section != "exchange":
        target = target.setdefault(section, {})
    if level == "options":
        target = target.setdefault("options", {})
    target[flag] = True

    def _unexpected_client(*_args, **_kwargs):
        pytest.fail("Activated a CCXT constructor before rejecting the configured testnet switch")

    monkeypatch.setattr(Deribit, "_init_ccxt", _unexpected_client)
    with pytest.raises(ConfigurationError, match="Deribit testnet"):
        Deribit(cfg, validate=False)


@pytest.mark.parametrize("explicit_false", [False, True])
def test_deribit_allows_normal_offline_client_construction(default_conf_usdt, explicit_false):
    cfg = _dry_config(default_conf_usdt)
    if explicit_false:
        flags = {"sandbox": False, "testnet": False}
        for section in _CCXT_SECTIONS:
            cfg["exchange"][section] = {**flags, "options": flags.copy()}
    exchange = Deribit(cfg, validate=False)
    try:
        for client in (exchange._api, exchange._api_async):
            assert urlparse(client.urls["api"]["rest"]).hostname == "www.deribit.com"
            assert not client.apiKey and not client.secret
    finally:
        exchange.close()


@pytest.mark.parametrize("section", _CCXT_SECTIONS)
@pytest.mark.parametrize(
    "settings",
    [
        {"hostname": "TEST.DERIBIT.COM."},
        {"urls": {"api": {"rest": "https://test.deribit.com:443/api/v2"}}},
        {"urls": {"api": {"ws": "wss://test.deribit.com/ws/api/v2"}}},
        {"urls": {"api": {"public": {"v2": "https://test.deribit.com/api/v2"}}}},
    ],
)
def test_deribit_rejects_explicit_test_host(default_conf_usdt, monkeypatch, section, settings):
    cfg = _dry_config(default_conf_usdt)
    cfg["exchange"][section] = settings

    def _unexpected_client(*_args, **_kwargs):
        pytest.fail("Activated a CCXT constructor before rejecting an explicit test host")

    monkeypatch.setattr(Deribit, "_init_ccxt", _unexpected_client)
    with pytest.raises(ConfigurationError, match="Deribit testnet"):
        Deribit(cfg, validate=False)


@pytest.mark.parametrize(
    "host", ["www.deribit.com", "test.deribit.com.example.invalid", "deribit-proxy.example.invalid"]
)
def test_deribit_allows_non_test_urls_in_offline_constructor(default_conf_usdt, host):
    cfg = _dry_config(default_conf_usdt)
    cfg["exchange"]["ccxt_config"] = {"urls": {"api": {"rest": f"https://{host}"}}}
    exchange = Deribit(cfg, validate=False)
    try:
        assert urlparse(exchange._api.urls["api"]["rest"]).hostname == host
        assert urlparse(exchange._api_async.urls["api"]["rest"]).hostname == host
    finally:
        exchange.close()
