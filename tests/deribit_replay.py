"""Offline Deribit replay fixtures and an independent audit of the required round trips.

Run `python -m tests.deribit_replay --help` for the audit. No exchange or bot is
constructed here. Record observed rows only after both legs have been asserted.
"""

import argparse
import json
import os
import re
from collections import Counter
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from urllib.parse import quote


START = "2025-01-01T00:00:00Z"
OHLCV = ("date", "open", "high", "low", "close", "volume")


def derive_four_hours(hourly, *, asof):
    """Aggregate closed, consecutive UTC hours only; reject gaps and duplicates.

    Input timestamps are candle-open times, as expected by Freqtrade. A 4h
    candle labelled 00:00 is not available until 04:00. Incomplete edge buckets
    are discarded, never filled; a missing interior hour makes input unusable.
    """
    import pandas as pd

    src = hourly.loc[:, list(OHLCV)].copy()
    dates = pd.DatetimeIndex(src["date"])
    if dates.tz is None or pd.Timestamp(asof).tzinfo is None:
        raise ValueError("timezone-aware UTC timestamps required")
    dates = dates.tz_convert("UTC")
    cutoff = pd.Timestamp(asof).tz_convert("UTC")
    src["date"] = dates
    src = src[src["date"] + pd.Timedelta(hours=1) <= cutoff]
    if src.empty:
        return src.reset_index(drop=True)
    dates = pd.DatetimeIndex(src["date"])
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("hourly source must be sorted and unique")
    if not dates.equals(dates.floor("h")):
        raise ValueError("timestamps not on UTC hour boundaries")
    if (src["date"].diff().dropna() != pd.Timedelta(hours=1)).any():
        raise ValueError("gap in hourly source")
    out = []
    for start, group in src.groupby(src["date"].dt.floor("4h"), sort=True):
        if len(group) == 4 and start + pd.Timedelta(hours=4) <= cutoff:
            out.append(
                (
                    start,
                    group["open"].iloc[0],
                    group["high"].max(),
                    group["low"].min(),
                    group["close"].iloc[-1],
                    group["volume"].sum(),
                )
            )
    return pd.DataFrame(out, columns=OHLCV) if out else src.iloc[:0].reset_index(drop=True)


def synthetic_bars(timeframe, *, price=60000.0, count=10):
    """Generated candles, never observed prices. For 4h, aggregate actual 1h inputs."""
    import pandas as pd

    if timeframe == "4h":
        hourly = synthetic_bars("1h", price=price, count=4 * count)
        return derive_four_hours(hourly, asof=pd.Timestamp(START) + pd.Timedelta(hours=4 * count))
    if timeframe not in (
        "1m",
        "3m",
        "5m",
        "10m",
        "15m",
        "30m",
        "1h",
        "2h",
        "3h",
        "6h",
        "12h",
        "1d",
    ):
        raise ValueError(f"unsupported synthetic replay interval: {timeframe}")
    freq = timeframe[:-1] + {"m": "min", "h": "h", "d": "D"}[timeframe[-1]]
    return pd.DataFrame(
        {
            "date": pd.date_range(START, periods=count, freq=freq),
            "open": float(price),
            "high": float(price) + 1,
            "low": float(price) - 1,
            "close": float(price),
            "volume": 20.0,
        }
    )


def coordinates(layer, pair, direction, timeframe, entry, exit_kind):
    mode = "perpetual" if ":" in pair else "spot"
    parts = (layer, mode, pair, direction, timeframe, entry, exit_kind, "ordinary-roundtrip")
    return {
        "case_id": "/".join(quote(str(part), safe=":-") for part in parts),
        "layer": layer,
        "market": mode,
        "pair": pair,
        "direction": direction,
        "timeframe": timeframe,
        "entry": entry,
        "exit": exit_kind,
        "role": "entry+exit",
        "tif": [
            leg.partition("-")[2] or ("GTC" if leg == "limit" else None)
            for leg in (entry, exit_kind)
        ],
        "trigger": None,
        "timeframe_source": "locally-derived-4h" if timeframe == "4h" else "native-interval",
        "price_source": "deterministic synthetic fixture, not exchange history",
    }


def core_manifest(layers=("request", "bot", "backtest")):
    """Expected dimensions from the guide, intentionally independent of test parameters."""
    for layer in layers:
        if layer not in ("request", "bot", "backtest"):
            raise ValueError(layer)
        choices = (
            ("market", "limit-GTC", "limit-IOC", "limit-FOK")
            if layer == "request"
            else ("market", "limit")
        )
        for base in ("BTC", "ETH", "SOL", "XRP"):
            contexts = [
                (f"{base}/USDC", "long"),
                (f"{base}/USDC:USDC", "long"),
                (f"{base}/USDC:USDC", "short"),
            ]
            if base == "BTC":
                contexts.append(("BTC/USDT", "long"))
            for (pair, side), tf, a, b in product(
                contexts,
                ("1m", "3m", "5m", "10m", "15m", "30m", "1h", "2h", "3h", "4h", "6h", "12h", "1d"),
                choices,
                choices,
            ):
                yield coordinates(layer, pair, side, tf, a, b)


def record_roundtrip(layer, pair, direction, timeframe, entry, exit_kind, **observations):
    """Append an observed two-leg case after assertions; do not preallocate 'passing' rows."""
    record = coordinates(layer, pair, direction, timeframe, entry, exit_kind)
    if set(record) & set(observations):
        raise ValueError("observations cannot replace case coordinates")
    record.update(observations)
    record.setdefault("result", "PASS")
    directory = os.environ.get("DERIBIT_EVIDENCE_DIR")
    if directory:
        out = Path(directory)
        if not out.is_absolute():
            raise ValueError("DERIBIT_EVIDENCE_DIR must be absolute")
        out.mkdir(parents=True, exist_ok=True)
        name = f"observed-{layer}-{os.getpid()}.jsonl"
        record["evidence_location"] = name
        with (out / name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, default=str, allow_nan=False, sort_keys=True) + "\n")
    return record


@cache
def expected_candle_hash(timeframe, layer):
    """Identify the exact synthetic window used in this layer, including its UTC spacing."""
    frame = synthetic_bars(timeframe, count=3 if layer == "request" else 10)
    return sha256(frame.to_csv(index=False).encode()).hexdigest()


def _decimal(value):
    return Decimal(str(value))


def _request_evidence(row, pair, qty):
    payloads = row["payloads"]
    amounts = row["payload_quantity"]
    if len(payloads) != 2 or list(map(_decimal, amounts)) != [qty, qty]:
        return False
    linear = ":" in pair
    instrument = pair.split(":")[0].replace("/", "_") + ("-PERPETUAL" if linear else "")
    for index, (p, leg) in enumerate(zip(payloads, (row["entry"], row["exit"]), strict=True)):
        kind, _, tif = leg.partition("-")
        if (
            p["type"] != kind
            or p["instrument_name"] != instrument
            or _decimal(p["amount"]) != qty
            or "contracts" in p
        ):
            return False
        if p.get("reduce_only", False) is not (linear and index == 1):
            return False
        if kind == "market":
            if "price" in p or "time_in_force" in p:
                return False
        elif (
            _decimal(p["price"]) != _decimal(row["price"])
            or p.get("time_in_force", "good_til_cancelled")
            != {"GTC": "good_til_cancelled", "IOC": "immediate_or_cancel", "FOK": "fill_or_kill"}[
                tif
            ]
        ):
            return False
    return True


def _verify_observation(row, spec):
    """Bind observations to the expected cell; recompute exact economics from independent inputs."""
    try:
        if spec is None or any(row.get(k) != v for k, v in spec.items()):
            return False
        layer, pair = spec["layer"], spec["pair"]
        if not re.fullmatch(rf"observed-{layer}-[0-9]+[.]jsonl", row["evidence_location"]):
            return False
        if row.get("source_file_matches", True) is not True:
            return False
        route = "linear" if ":" in pair else "routed" if pair.endswith("/USDC") else "native"
        sides = ["buy", "sell"] if spec["direction"] == "long" else ["sell", "buy"]
        if (
            row["route"] != route
            or row["leg_sides"] != sides
            or row["candle_sha256"] != expected_candle_hash(spec["timeframe"], layer)
        ):
            return False
        stake, leverage, price, step = [
            _decimal(row[k]) for k in ("stake", "leverage", "price", "step")
        ]
        if (stake, leverage, price, step) != (60, 1, 60000, Decimal(".0001")):
            return False
        expected = (stake * leverage / price / step).to_integral_value(rounding=ROUND_DOWN) * step
        multiplier = Decimal(".0001") if ":" in pair else Decimal(1)
        if (
            _decimal(row["raw_multiplier"]) != multiplier
            or _decimal(row["remaining_exposure"]) != 0
            or _decimal(row["expected_quantity"]) != expected
            or not isinstance(row["filled_quantity"], list)
            or list(map(_decimal, row["filled_quantity"])) != [expected, expected]
        ):
            return False
        if layer == "request":
            return _request_evidence(row, pair, expected)
        return (
            row["executed_entry"] == spec["entry"]
            and row["executed_exit"] == spec["exit"]
            and row["exit_reason"] == "exit_signal"
            and abs(_decimal(row["wallet"]) - 1000) <= Decimal("0.0000001")
            and abs(_decimal(row.get("realized_pnl", row.get("pnl")))) <= Decimal("0.0000001")
        )
    except (KeyError, ValueError, TypeError, InvalidOperation, ZeroDivisionError):
        return False


def audit(rows, layers):
    expected = {r["case_id"]: r for r in core_manifest(layers)}
    seen = Counter(r["case_id"] for r in rows)
    missing = sorted(expected.keys() - seen.keys())
    extra = sorted(seen.keys() - expected.keys())
    duplicates = sorted(k for k, v in seen.items() if v > 1)
    invalid = sorted(
        r["case_id"]
        for r in rows
        if r.get("result") != "PASS" or not _verify_observation(r, expected.get(r["case_id"]))
    )
    summary = {
        "expected": len(expected),
        "observed": len(rows),
        "missing": missing,
        "unexpected": extra,
        "duplicates": duplicates,
        "unsuccessful": invalid,
    }
    summary["complete"] = not (missing or extra or duplicates or invalid)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit offline Deribit round-trip evidence")
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="directory of observed-*.jsonl files (repeatable)",
    )
    parser.add_argument("--output", type=Path, required=True, help="new, empty output directory")
    parser.add_argument("--layer", action="append", choices=("request", "bot", "backtest"))
    args = parser.parse_args(argv)
    if any(not p.is_dir() for p in args.input):
        parser.error("input must exist")
    layers = args.layer or ["request", "bot", "backtest"]
    if len(set(layers)) != len(layers):
        parser.error("duplicate requested layer")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in sorted(p for directory in args.input for p in directory.glob("observed-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["layer"] in layers:
                    row["source_file_matches"] = row.get("evidence_location") == path.name
                    rows.append(row)
    with (args.output / "expected.jsonl").open("x", encoding="utf-8") as stream:
        for row in core_manifest(layers):
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    result = audit(rows, layers)
    observed = {row["case_id"]: row for row in rows}
    bad = set(result["unsuccessful"]) | set(result["duplicates"])
    with (args.output / "ledger.jsonl").open("x", encoding="utf-8") as stream:
        for expected in core_manifest(layers):
            case_id = expected["case_id"]
            row = dict(observed.get(case_id, expected))
            if case_id not in observed:
                row.update(result="BLOCKED", reason="no observed row; inspect pytest report")
            elif case_id in bad:
                row.update(result="FAIL", reason="invalid or duplicated observed row")
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    with (args.output / "coverage.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
    print(
        f"{result['observed']} observed / {result['expected']} expected; "
        f"complete={result['complete']}"
    )
    return int(not result["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
