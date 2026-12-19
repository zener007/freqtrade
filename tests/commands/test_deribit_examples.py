"""Exercise the shipped configs and CLI handlers from an empty working directory."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from pandas import DataFrame
from pandas.testing import assert_frame_equal

from freqtrade.commands import Arguments
from freqtrade.configuration import Configuration, validate_config_consistency
from freqtrade.configuration.directory_operations import create_userdata_dir
from freqtrade.enums import RunMode
from freqtrade.exceptions import ConfigurationError
from freqtrade.exchange import Exchange
from freqtrade.resolvers import ExchangeResolver, StrategyResolver
from tests.deribit_helpers import market, offline_exchange, offline_transport


EXAMPLES = Path(__file__).resolve().parents[2] / "config_examples" / "deribit"
COINS = ("BTC", "ETH", "SOL", "XRP")
NATIVE_TIMEFRAMES = {"1m", "3m", "5m", "10m", "15m", "30m", "1h", "2h", "3h", "6h", "12h", "1d"}


@pytest.fixture
def isolated_example_dir(tmp_path, monkeypatch):
    # Undo the upstream autouse fake for this test: require real paths and directory creation.
    monkeypatch.setattr(
        "freqtrade.configuration.configuration.create_userdata_dir", create_userdata_dir
    )
    for key in list(os.environ):
        if key.startswith("FREQTRADE__"):
            monkeypatch.delenv(key)
    workspace = tmp_path / "empty"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    userdir = tmp_path / "data-and-results"
    create_userdata_dir(str(userdir), create_dir=True)
    with offline_transport():
        yield userdir


def inputs(suite, userdir):
    return ["-c", str(EXAMPLES / f"config_deribit_{suite}.json"), "--userdir", str(userdir)]


def argv(arguments):
    return Arguments(arguments).get_parsed_arg()


def run_cli(arguments):
    args = argv(arguments)
    args["func"](args)


def cases(suite):
    if suite == "spot_usdt":
        return ["BTC/USDT"]
    return [f"{base}/USDC" + (":USDC" if suite == "futures" else "") for base in COINS]


@pytest.mark.parametrize("suite", ["spot", "futures", "spot_usdt"])
def test_examples_load_and_validate(suite, isolated_example_dir, capsys):
    common = inputs(suite, isolated_example_dir)
    run_cli(["show-config", *common])
    shown = json.loads(capsys.readouterr().out.split("Your combined configuration is:")[-1])
    assert shown["exchange"]["pair_whitelist"] == cases(suite)
    assert shown["dry_run"] is True

    args = argv(["backtesting", *common, "--strategy-path", str(EXAMPLES / "strategies")])
    config = Configuration(args, RunMode.DRY_RUN).get_config()
    strategy = StrategyResolver.load_strategy(config)
    validate_config_consistency(config)
    assert config["dry_run"] is True
    assert config["stake_amount"] == 50 and config["dry_run_wallet"] == 1000
    assert config["db_url"] == "sqlite://" and config["force_entry_enable"] is False
    assert config["exchange"]["enable_ws"] is False
    assert config["user_data_dir"] == isolated_example_dir
    assert not any(
        config.get(service, {}).get("enabled", False)
        for service in ["telegram", "discord", "webhook", "api_server", "external_message_consumer"]
    )
    assert config["order_types"]["entry"] == config["order_types"]["exit"] == "limit"
    assert config["order_types"]["stoploss_on_exchange"] is False
    assert config["order_time_in_force"] == {"entry": "GTC", "exit": "GTC"}
    assert strategy.can_short == (suite == "futures")
    assert strategy.timeframe == "5m" and strategy.startup_candle_count == 200
    fixtures = [market(pair, routed=suite == "spot") for pair in cases(suite)]
    with offline_exchange(config, fixtures) as exchange:
        exchange.validate_config(config)
        assert set(exchange.get_markets(tradable_only=True)) == set(cases(suite))
    # Only past and current candles may influence a signal; compare a full run with a prefix.
    closes = 100 + np.sin(np.arange(260) * 0.1) * 3 + np.cos(np.arange(260) * 0.7)
    candles = DataFrame(
        {
            "open": closes,
            "high": closes + 1,
            "low": closes - 1,
            "close": closes,
            "volume": np.ones(260),
        }
    )
    meta = {"pair": cases(suite)[0]}

    def signals(data):
        data = strategy.populate_indicators(data.copy(), meta)
        data = strategy.populate_entry_trend(data, meta)
        return strategy.populate_exit_trend(data, meta)

    actual = signals(candles)
    assert_frame_equal(actual.iloc[:230], signals(candles.iloc[:230]))
    assert {"enter_long", "exit_long", "ema", "rsi", "upper", "lower"} <= set(actual)
    if suite == "futures":
        assert {"enter_short", "exit_short"} <= set(actual)
        assert strategy.leverage(meta["pair"], datetime.now(UTC), 100, 3, 5, None, "short") == 1
    else:
        assert "enter_short" not in actual


def test_effective_unsafe_override_refused(isolated_example_dir, monkeypatch):
    # No non-dry file or worker: merge an override in this disposable process, then call
    # only the resolver, with transports and pre-authentication client factory both guarded.
    monkeypatch.setenv("FREQTRADE__DRY_RUN", "false")
    args = argv(["show-config", *inputs("futures", isolated_example_dir)])
    effective = Configuration(args).get_config()
    assert effective["dry_run"] is False
    assert effective["runmode"] == RunMode.LIVE

    def unexpected_client(*args, **kwargs):
        pytest.fail("unsafe config reached CCXT construction")

    monkeypatch.setattr("freqtrade.exchange.Exchange._init_ccxt", unexpected_client)
    with pytest.raises(ConfigurationError, match="simulation-only"):
        ExchangeResolver.load_exchange(effective, validate=False)


def test_list_deribit_modes(isolated_example_dir, capsys):
    run_cli(["list-exchanges", "--search", "deribit", "--no-color"])
    table = capsys.readouterr().out
    assert all(word in table for word in ("deribit", "spot", "isolated", "futures"))
    assert "(Supported)" not in table


@pytest.mark.parametrize("suite", ["spot", "futures", "spot_usdt"])
def test_list_sample_pairs_and_timeframes(suite, isolated_example_dir, monkeypatch, capsys):
    # Only replace the data source. Keep CCXT market parsing, the subclass, its
    # actual tradability filter, the CLI argument parser, and the native timeframe map.
    rows = [
        market(pair, routed=section == "spot")["info"]
        for section in ("spot", "futures", "spot_usdt")
        for pair in cases(section)
    ]

    async def instruments(params=None):
        return {"jsonrpc": "2.0", "result": rows}

    async def currencies(params=None):
        return {"jsonrpc": "2.0", "result": []}

    # CCXT binds generated REST methods to the client instance during initialization.
    # Install the fakes on that instance, before reload_markets can invoke it.
    create_client = Exchange._init_ccxt

    def offline_client(exchange, exchange_config, sync, ccxt_kwargs):
        client = create_client(exchange, exchange_config, sync, ccxt_kwargs)
        if sync:
            monkeypatch.setattr(
                client,
                "fetch_tickers",
                lambda *a, **k: {pair: {"last": 100} for pair in client.markets},
            )
        else:
            monkeypatch.setattr(client, "publicGetGetInstruments", instruments)
            monkeypatch.setattr(client, "publicGetGetCurrencies", currencies)
        return client

    monkeypatch.setattr(Exchange, "_init_ccxt", offline_client)
    common = inputs(suite, isolated_example_dir)
    quote = "USDT" if suite == "spot_usdt" else "USDC"
    run_cli(["list-pairs", *common, "--quote", quote, "--print-json"])
    assert set(json.loads(capsys.readouterr().out)) == set(cases(suite))
    run_cli(["list-timeframes", *common, "--one-column"])
    assert set(capsys.readouterr().out.splitlines()) == NATIVE_TIMEFRAMES


def test_public_capture_replay_contract(tmp_path, monkeypatch):
    """Public preparation writes verified data or a blocked result, never filled gaps."""
    from config_examples.deribit import capture_public_sample as capture
    from config_examples.deribit.replay_public_sample import checked

    seen = []

    def sample_reply(method, params):
        assert method in capture.METHODS and params["instrument_name"] in capture.INSTRUMENTS
        seen.append((method, params.copy()))
        if method == "get_instrument":
            result = {"instrument_name": params["instrument_name"], "is_active": True}
        elif method == "get_funding_rate_history":
            assert params["start_timestamp"] < capture.START
            result = [
                {"timestamp": ts, "interest_1h": 0, "interest_8h": 0.0008}
                for ts in range(capture.START, capture.END, 3_600_000)
            ]
        else:
            size = 60_000 * int(params["resolution"])
            ticks = list(range(params["start_timestamp"], params["end_timestamp"] + 1, size))
            result = {"status": "ok", "ticks": ticks}
            for key in ("open", "high", "low", "close", "volume"):
                result[key] = [50] * len(ticks)
        return result, {"method": method}

    monkeypatch.setattr(capture, "public_read", sample_reply)
    with offline_transport():
        destination = tmp_path / "capture"
        assert capture.capture(destination) == 0
        manifest = json.loads((destination / "manifest.json").read_bytes())
        assert len(seen) == 13
        assert len(checked(destination, manifest, "BTC_USDT", "5m")) == 1152
        assert len(checked(destination, manifest, "BTC_USDC-PERPETUAL", "funding")) == 96
        with pytest.raises(FileExistsError):
            capture.capture(destination)
        (destination / "BTC_USDT-5m.json").write_text("[]")
        with pytest.raises(ValueError, match="checksum mismatch"):
            checked(destination, manifest, "BTC_USDT", "5m")


def test_observed_replay_requires_guard(monkeypatch):
    from config_examples.deribit.replay_public_sample import require_guard

    monkeypatch.delenv("DERIBIT_OFFLINE_GUARD", raising=False)
    with pytest.raises(SystemExit, match="deribit_run_offline"):
        require_guard()
