"""Offline-only synthetic Deribit market, client, and request fixtures.

The figures are deliberately controlled inputs, not a list of current instruments.
No CCXT order formatter, precision converter, or response parser is mocked.
"""

import socket
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from decimal import ROUND_DOWN, Decimal

import ccxt
import ccxt.async_support as ccxt_async
import ccxt.pro as ccxt_pro
import pytest

from freqtrade.enums import RunMode
from freqtrade.resolvers import ExchangeResolver


def expected_base(raw, step):
    qty, tick = Decimal(str(raw)), Decimal(str(step))
    if not (qty.is_finite() and qty > 0 and tick.is_finite() and tick > 0):
        raise ValueError("quantity and increment must be finite and positive")
    return (qty / tick).to_integral_value(rounding=ROUND_DOWN) * tick


def market(
    symbol,
    *,
    contract_size=None,
    step=None,
    minimum=None,
    price_tick=0.1,
    max_leverage=10,
    routed=False,
):
    base, rest = symbol.split("/")
    quote, _, settle = rest.partition(":")
    swap = bool(settle)
    instrument_id = f"{base}_{quote}" + ("-PERPETUAL" if swap else "")
    step = float(step if step is not None else 0.0001 if swap else 0.00000001)
    tick = float(price_tick)
    minimum = float(minimum) if minimum is not None else step
    multiplier = float(contract_size) if contract_size is not None else 0.0001 if swap else 1.0
    raw = {
        "instrument_name": instrument_id,
        "base_currency": base,
        "quote_currency": quote,
        "counter_currency": quote,
        "kind": "future" if swap else "spot",
        "instrument_type": "linear" if swap else "spot",
        "is_active": True,
        "min_trade_amount": step,
        "contract_size": multiplier,
        "tick_size": tick,
        "is_csr": bool(routed),
        "is_cbe_routed": bool(routed),
    }
    if swap:
        raw.update(
            settlement_period="perpetual",
            settlement_currency=settle,
            max_leverage=max_leverage,
            expiration_timestamp=32503708800000,
        )
    return {
        "id": instrument_id,
        "symbol": symbol,
        "base": base,
        "quote": quote,
        "settle": settle or None,
        "baseId": base,
        "quoteId": quote,
        "settleId": settle or None,
        "swap": swap,
        "linear": True if swap else None,
        "inverse": False if swap else None,
        "contract": swap,
        "spot": not swap,
        "margin": False,
        "option": False,
        "future": False,
        "active": True,
        "type": "swap" if swap else "spot",
        "contractSize": multiplier,
        "expiry": raw.get("expiration_timestamp"),
        "maker": 0.0,
        "taker": 0.0,
        "percentage": True,
        "precision": {"price": tick, "amount": step},
        "limits": {
            "amount": {"min": minimum, "max": None},
            "price": {"min": tick, "max": None},
            "cost": {"min": None, "max": None},
            "leverage": {"min": None, "max": max_leverage if swap else None},
        },
        "info": raw,
    }


def _blocked(*args, **kwargs):
    raise AssertionError("offline Deribit fixture forbids transport and authentication")


@contextmanager
def offline_transport():
    """Fail the case on an unexpected network or CCXT signing attempt."""
    with pytest.MonkeyPatch.context() as mp:
        for name in ("connect", "connect_ex", "sendto"):
            original = getattr(socket.socket, name)

            def guarded(s, *args, _f=original, **kwargs):
                if s.family != socket.AF_UNIX:
                    _blocked()
                return _f(s, *args, **kwargs)

            mp.setattr(socket.socket, name, guarded)
        mp.setattr(socket, "getaddrinfo", _blocked)
        for cls in (ccxt.deribit, ccxt_async.deribit, ccxt_pro.deribit):
            for name in ("sign", "fetch", "fetch2", "request", "authenticate", "watch"):
                if hasattr(cls, name):
                    mp.setattr(cls, name, _blocked)
        yield


@contextmanager
def offline_exchange(config, markets, *, exchange_cls=None):
    """Construct guarded real clients without any inherited credentials or real requests."""
    cfg = deepcopy(config)
    if cfg.get("dry_run") is not True or cfg.get("runmode") == RunMode.LIVE:
        raise AssertionError("only a genuine dry-run configuration may enter this harness")
    safe_keys = {"pair_whitelist", "pair_blacklist", "markets_refresh_interval"}
    cfg["exchange"] = {k: v for k, v in cfg["exchange"].items() if k in safe_keys}
    cfg["exchange"].update(name="deribit", enable_ws=False)
    cfg.setdefault("runmode", RunMode.DRY_RUN)
    with offline_transport():
        if exchange_cls is None:
            ex = ExchangeResolver.load_exchange(cfg, validate=False)
            if type(ex).__name__ != "Deribit":
                ex.close()
                raise AssertionError("dedicated Deribit adapter did not resolve")
        else:
            ex = exchange_cls(cfg, validate=False)
        try:
            if isinstance(markets, Mapping):
                markets = markets.values()
            data = list(markets)
            for client in (ex._api, ex._api_async):
                assert client.precisionMode == ccxt.TICK_SIZE
                client.set_markets(deepcopy(data))
            ex._markets = ex._api.markets
            ex._deribit_offline_fixture = True
            yield ex
        finally:
            ex._deribit_offline_fixture = False
            ex.close()


@contextmanager
def capture_orders(
    monkeypatch,
    exchange,
    *,
    filled="0",
    average=None,
    state=None,
    stop_field="trigger_price",
    include_fill=False,
):
    """Return [(buy|sell, raw payload)]; isolated object only, all changes restored."""
    if not getattr(exchange, "_deribit_offline_fixture", False):
        raise AssertionError("serialization requires offline_exchange's guard")
    requests = []
    replies = []

    def fake(side, query):
        raw = deepcopy(query)
        requests.append((side, raw))
        qty = raw["amount"] if filled == "full" else str(filled)
        order = {
            "order_id": f"SIM-{len(requests)}",
            "order_type": raw["type"],
            "instrument_name": raw["instrument_name"],
            "amount": raw["amount"],
            "filled_amount": qty,
            "average_price": average,
            "order_state": state
            or ("filled" if Decimal(qty) == Decimal(raw["amount"]) else "open"),
            "direction": side,
            "price": raw.get("price", "market_price"),
            "time_in_force": raw.get("time_in_force", "good_til_cancelled"),
            "creation_timestamp": 1704067200000,
            "last_update_timestamp": 1704067200000,
            "reduce_only": raw.get("reduce_only", False),
        }
        if "trigger_price" in raw:
            order[stop_field] = raw["trigger_price"]
        trades = []
        if include_fill and Decimal(qty) > 0:
            trades.append(
                {
                    "trade_id": f"SIM-FILL-{len(requests)}",
                    "order_id": order["order_id"],
                    "timestamp": 1704067200000,
                    "instrument_name": raw["instrument_name"],
                    "order_type": raw["type"],
                    "amount": qty,
                    "price": average,
                    "direction": side,
                    "liquidity": "T",
                    "fee": "0.0024",
                    "fee_currency": "USDC",
                }
            )
        replies.append({"order": deepcopy(order), "trades": deepcopy(trades)})
        return {"jsonrpc": "2.0", "result": {"order": order, "trades": trades}}

    with monkeypatch.context() as mp:
        mp.setattr(exchange._api, "privateGetBuy", lambda q: fake("buy", q))
        mp.setattr(exchange._api, "privateGetSell", lambda q: fake("sell", q))
        for client in (exchange._api, exchange._api_async):
            for method in ("set_leverage", "set_margin_mode"):
                mp.setattr(client, method, _blocked)
        # After construction, within this guarded context only; no worker or saved config involved.
        mp.setitem(exchange._config, "dry_run", False)
        yield requests
        _trace_fixture_case(exchange, requests, replies)


def _trace_fixture_case(exchange, calls, response_fields):
    """Record *observations*, not verdicts: JUnit must confirm the case actually passed."""
    import json
    import os
    from pathlib import Path

    directory = os.environ.get("DERIBIT_EVIDENCE_DIR")
    case = os.environ.get("PYTEST_CURRENT_TEST", "").removesuffix(" (call)")
    if not directory or not case or "::test_core_request_grid[" in case:
        return
    out = Path(directory)
    if not out.is_absolute():
        raise ValueError("DERIBIT_EVIDENCE_DIR must be absolute")
    out.mkdir(parents=True, exist_ok=True)
    evidence = {
        "case_id": case,
        "source": "fake transport; real CCXT serializer/parser",
        "mode": str(exchange.trading_mode),
        "submission_count": len(calls),
        "payloads": [{"side": side, **payload} for side, payload in calls],
        "fabricated_responses": response_fields,
    }
    with (out / f"supplemental-request-{os.getpid()}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(evidence, allow_nan=False, sort_keys=True) + "\n")
