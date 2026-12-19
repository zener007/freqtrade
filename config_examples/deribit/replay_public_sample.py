"""Run the shipped strategies against a hash-checked public capture in a fresh output tree.

Use tests/deribit_run_offline.py: the replay refuses to construct a client without
an active network guard, and it accepts no API keys, URLs or strategy overrides.
"""

import argparse
import hashlib
import json
import os
import socket
from pathlib import Path


EXAMPLES = Path(__file__).resolve().parent
PAIRS = {
    "BTC_USDT": "BTC/USDT",
    "BTC_USDC-PERPETUAL": "BTC/USDC:USDC",
    "ETH_USDC-PERPETUAL": "ETH/USDC:USDC",
}
FROM_MS, END_MS = 1796083200000, 1796428800000


def require_guard():
    if os.environ.get("DERIBIT_OFFLINE_GUARD") != "1":
        raise SystemExit("Run this replay through tests/deribit_run_offline.py.")
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            with socket.socket(family, socket.SOCK_STREAM):
                raise SystemExit("IP sockets are available; refusing to run.")
        except PermissionError:
            pass


def checked(source, manifest, name, series):
    key = f"{name}/{series}"
    item = manifest["sets"][key]
    if item["status"] != "PASS":
        raise ValueError(f"{key}: public capture was blocked: {item.get('error')}")
    filename = f"{name}-{'instrument' if series == 'metadata' else series}.json"
    if item["file"] != filename:
        raise ValueError(f"Unexpected filename for {key}")
    data = (source / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"{key}: checksum mismatch")
    return json.loads(data)


def replay(source, dest):
    require_guard()
    import ccxt
    import pandas as pd

    from freqtrade.commands import Arguments
    from freqtrade.commands.optimize_commands import setup_optimize_configuration
    from freqtrade.configuration.directory_operations import create_userdata_dir
    from freqtrade.data.history.datahandlers import get_datahandler
    from freqtrade.enums import CandleType, RunMode
    from freqtrade.optimize.backtesting import Backtesting
    from tests.deribit_helpers import offline_exchange, offline_transport

    manifest_bytes = (source / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest["from_ms"], manifest["end_exclusive_ms"]) != (FROM_MS, END_MS):
        raise ValueError("This replay is for the 1-5 December 2026 UTC capture.")
    if dest.is_relative_to(source) or dest.is_relative_to(EXAMPLES.parents[1]):
        raise ValueError("The new output directory must be outside the source inputs and checkout.")
    dest.mkdir(parents=True, exist_ok=False)
    handlers = get_datahandler(dest / "prices", "feather")
    report = {
        "input_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "timeframe": "5m",
        "history_from_utc": "2026-12-01",
        "replay_from_utc": "2026-12-02",
        "end_exclusive_utc": "2026-12-05",
        "source": "observed public Deribit market data",
        "note": "Instrument metadata is from capture time, not historical account metadata. "
        "Fills, fees, traded-price mark proxy and liquidation are simulated. "
        "Zero trades do not validate order sizing.",
        "runs": {},
    }
    for instrument, pair in PAIRS.items():
        future = ":" in pair
        name = "futures" if future else "spot_usdt"
        report_file = dest / "observed-report.json"
        try:
            raw_market = checked(source, manifest, instrument, "metadata")
            if raw_market.get("instrument_name") != instrument:
                raise ValueError("Wrong instrument in metadata.")
            with offline_transport():
                parser = ccxt.deribit()
                parser.publicGetGetInstruments = lambda params, row=raw_market: {"result": [row]}
                # Run the actual pinned CCXT market decoder on captured metadata.
                markets = parser.fetch_markets()
                if len(markets) != 1 or markets[0]["symbol"] != pair:
                    raise ValueError("Captured instrument did not decode to the expected symbol.")
                fee = markets[0]["taker"]
                if not isinstance(fee, (float, int)) or fee < 0:
                    raise ValueError("No usable public taker fee for conservative fee modelling.")
                lines = [("5m", CandleType.FUTURES if future else CandleType.SPOT)]
                if future:
                    lines += [("1h", CandleType.FUTURES), ("funding", CandleType.FUNDING_RATE)]
                counts = {}
                for series, kind in lines:
                    rows = checked(source, manifest, instrument, series)
                    period = 300_000 if series == "5m" else 3_600_000
                    if [r[0] for r in rows] != list(range(FROM_MS, END_MS, period)):
                        raise ValueError(f"Gaps, duplicate or wrong period in {pair}/{series}.")
                    if kind == CandleType.FUNDING_RATE:
                        # Columns are time, realized one-hour rate and eight-hour rate.
                        # Never charge the eight-hour number once per hour.
                        frame = pd.DataFrame(
                            [[ts, one] for ts, one, _ in rows], columns=["date", "funding_rate"]
                        )
                    else:
                        frame = pd.DataFrame(
                            rows, columns=["date", "open", "high", "low", "close", "volume"]
                        )
                    frame["date"] = pd.to_datetime(frame["date"], unit="ms", utc=True)
                    handlers.ohlcv_store(pair, "1h" if series == "funding" else series, frame, kind)
                    counts[series] = len(rows)
                userdir = create_userdata_dir(str(dest / instrument), create_dir=True)
                args = [
                    "backtesting",
                    "-c",
                    str(EXAMPLES / f"config_deribit_{name}.json"),
                    "--strategy-path",
                    str(EXAMPLES / "strategies"),
                    "--userdir",
                    str(userdir),
                    "--datadir",
                    str(dest / "prices"),
                    "--cache",
                    "none",
                    "--timerange",
                    "20261202-20261205",
                    "--export",
                    "none",
                ]
                config = setup_optimize_configuration(
                    Arguments(args).get_parsed_arg(), RunMode.BACKTEST
                )
                config["exchange"]["pair_whitelist"] = [pair]
                config["fee"] = fee
                with offline_exchange(config, markets) as exchange:
                    engine = Backtesting(config, exchange=exchange)
                    try:
                        engine.start()
                        stats = engine.results["strategy"][config["strategy"]]
                        trades = [
                            {
                                k: t.get(k)
                                for k in (
                                    "pair",
                                    "is_short",
                                    "amount",
                                    "stake_amount",
                                    "open_rate",
                                    "close_rate",
                                    "profit_abs",
                                    "funding_fees",
                                    "exit_reason",
                                )
                            }
                            for t in stats["trades"]
                        ]
                        report["runs"][pair] = {
                            "status": "PASS",
                            "observed_row_counts": counts,
                            "model_fee_per_side": fee,
                            "trades": trades,
                            "final_balance": float(stats["final_balance"]),
                            "profit_abs": float(stats["profit_total_abs"]),
                            "max_drawdown_abs": float(stats["max_drawdown_abs"]),
                        }
                    finally:
                        Backtesting.cleanup()
        except (OSError, ValueError, KeyError) as error:
            report["runs"][pair] = {"status": "BLOCKED", "reason": str(error)}
        report_file.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return int(any(x["status"] != "PASS" for x in report["runs"].values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input_directory", type=Path)
    cli.add_argument("new_output_directory", type=Path)
    arguments = cli.parse_args()
    raise SystemExit(
        replay(arguments.input_directory.resolve(), arguments.new_output_directory.resolve())
    )
