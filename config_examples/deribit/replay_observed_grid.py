"""Replay the shipped Deribit strategies on fixed, hash-checked observed inputs, offline.

Run with tests/deribit_run_offline.py. This file never fetches public or private data.
A zero-trade run and a forced end-of-window exit are not evidence of natural sizing.
"""

import argparse
import json
from collections import Counter
from decimal import ROUND_DOWN, Decimal
from hashlib import sha256
from pathlib import Path

from config_examples.deribit.replay_public_sample import EXAMPLES, checked, require_guard


# Both constants are UTC midnight; the second is exclusive.
START, END = 1796169600000, 1796428800000
INTERVALS = ("1m", "3m", "5m", "10m", "15m", "30m", "1h", "2h", "3h", "4h", "6h", "12h", "1d")
BASES = ("BTC", "ETH", "SOL", "XRP")
WARMUP = 200


class InsufficientWarmup(ValueError):
    """Observed series cannot satisfy the required startup period."""


def seconds(timeframe):
    return int(timeframe[:-1]) * {"m": 60, "h": 3600, "d": 86400}[timeframe[-1]]


def frame_for(source, catalog, instrument, series):
    import pandas as pd

    key = f"{instrument}/{series}"
    rows = checked(source, catalog, instrument, series)
    item = catalog["sets"][key]
    period = 3_600_000 if series == "funding" else seconds(series) * 1000
    start, end = item["from_ms"], item["end_exclusive_ms"]
    phase = start % period
    if (
        not END - period < end <= END
        or not 0 < start <= START
        or end % period != phase
        or item.get("series_phase_ms", phase) != phase
        or (series in ("funding", "1h") and phase != 0)
        or (series == "funding" and start != START)
    ):
        raise ValueError(f"{key}: invalid observation boundaries")
    if [r[0] for r in rows] != list(range(start, end, period)):
        raise ValueError(f"{key}: gaps, duplicates, or incorrect interval")
    if series == "funding":
        frame = pd.DataFrame([[ts, one] for ts, one, _ in rows], columns=["date", "funding_rate"])
    else:
        frame = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    frame["date"] = pd.to_datetime(frame["date"], unit="ms", utc=True)
    return frame


def decode_market(source, catalog, name, pair):
    import ccxt

    from tests.deribit_helpers import offline_transport

    metadata = checked(source, catalog, name, "metadata")
    if metadata.get("instrument_name") != name:
        raise ValueError(f"{name}: incorrect instrument metadata")
    with offline_transport():
        parser = ccxt.deribit()
        parser.publicGetGetInstruments = lambda params: {"result": [metadata]}
        result = parser.fetch_markets()
        if len(result) != 1 or result[0]["symbol"] != pair:
            raise ValueError(f"{name}: actual CCXT decoder did not resolve {pair}")
        market = result[0]
    if not isinstance(market.get("taker"), (int, float)) or market["taker"] < 0:
        raise ValueError(f"{name}: missing public fee")
    return market


def verify_trade(trade, market, stake, fee):
    """Compare real-engine order quantities with a decimal oracle; do not derive the
    expected size from the rounded result or assume a zero-trade run verifies anything.
    """
    entry, *exits = trade.orders
    if trade.is_open or not exits or any(o.ft_is_open for o in trade.orders):
        raise ValueError("missing closed legs")
    rate, step = Decimal(str(entry.safe_price)), Decimal(str(market["precision"]["amount"]))
    expected = (Decimal(str(stake)) * Decimal(str(trade.leverage)) / rate / step).to_integral_value(
        rounding=ROUND_DOWN
    ) * step
    fills = [Decimal(str(o.safe_filled)) for o in trade.orders]
    if (
        fills[0] != expected
        or sum(fills[1:]) != expected
        or any(o.side == entry.side for o in exits)
    ):
        raise ValueError(f"coin sizing mismatch: expected {expected}, fills {fills}")
    gross = sum(
        (1 if o.side == "sell" else -1) * o.safe_filled * o.safe_price for o in trade.orders
    )
    model_fees = sum(o.safe_filled * o.safe_price * fee for o in trade.orders)
    oracle_pnl = gross - model_fees + (trade.funding_fees or 0.0)
    if abs(trade.close_profit_abs - oracle_pnl) > 1e-6:
        raise ValueError(f"profit mismatch: expected {oracle_pnl}, got {trade.close_profit_abs}")
    return {
        "direction": "short" if trade.is_short else "long",
        "exit_reason": trade.exit_reason,
        "order_sides": [o.side for o in trade.orders],
        "amounts": [str(v) for v in fills],
        "expected_quantity": str(expected),
        "raw_multiplier": market.get("contractSize"),
        "step": str(step),
        "open_rate": trade.open_rate,
        "close_rate": trade.close_rate,
        "approved_stake": stake,
        "effective_rounded_stake": trade.stake_amount,
        "leverage": trade.leverage,
        "entry_utc": trade.open_date_utc.isoformat(),
        "exit_utc": trade.close_date_utc.isoformat(),
        "fees": model_fees,
        "funding_fees": trade.funding_fees,
        "profit_abs": trade.close_profit_abs,
    }


def require_exact_frame(expected, loaded, label):
    """Never accept a re-bucketed, imputed or silently truncated historical series."""
    if len(expected) != len(loaded):
        raise ValueError(f"{label}: expected {len(expected)} rows, loaded {len(loaded)}")
    for name in expected:
        left = expected[name].reset_index(drop=True)
        right = loaded[name].reset_index(drop=True)
        if name == "date":
            left, right = left.dt.as_unit("ns"), right.dt.as_unit("ns")
        if not left.eq(right).all():
            raise ValueError(f"{label}: loader changed source column {name}")


def verify_loaded(engine, loaded, frames, pair, tf):
    import pandas as pd

    period = pd.Timedelta(seconds=seconds(tf))
    start, end = (pd.Timestamp(t, unit="ms", tz="UTC") for t in (START, END))
    bars = frames[tf]
    expected = bars.loc[(bars.date >= start - WARMUP * period) & (bars.date + period <= end)]
    require_exact_frame(expected, loaded, "strategy history")
    if ":" in pair:
        hourly = frames["1h"][["date", "open"]].merge(frames["funding"], on="date")
        hourly = hourly.loc[(hourly.date >= start) & (hourly.date < end)]
        if len(hourly) != (END - START) // 3_600_000:
            raise ValueError("observed hourly funding/proxy missing during evaluation")
        expected_fees = hourly.rename(columns={"open": "open_mark", "funding_rate": "open_fund"})
        require_exact_frame(expected_fees, engine.futures_data[pair], "funding and proxy history")
    evaluation = expected.loc[expected.date >= start]
    if evaluation.empty:
        raise ValueError("no completed native bars in the fixed evaluation window")
    return evaluation["date"].iloc[0], evaluation["date"].iloc[-1]


def run_engine(pair, tf, market, prices, frames, userdir):
    import pandas as pd

    from freqtrade.commands import Arguments
    from freqtrade.commands.optimize_commands import setup_optimize_configuration
    from freqtrade.configuration.directory_operations import create_userdata_dir
    from freqtrade.data.history.datahandlers import get_datahandler
    from freqtrade.enums import CandleType, RunMode
    from freqtrade.exceptions import ConfigurationError
    from freqtrade.optimize.backtesting import Backtesting
    from freqtrade.persistence.trade_model import LocalTrade
    from tests.deribit_helpers import offline_exchange

    bars = frames[tf]
    if not bars["date"].is_unique:
        raise ValueError("duplicate timestamps in strategy bars")
    warmup = int(
        (
            (bars.date + pd.Timedelta(seconds=seconds(tf)))
            <= pd.Timestamp(START, unit="ms", tz="UTC")
        ).sum()
    )
    if warmup < WARMUP:
        raise InsufficientWarmup(f"{tf}: only {warmup} complete pre-window bars; requires {WARMUP}")
    swap = ":" in pair
    # Each cell has isolated inputs and output so a 1h strategy cannot overwrite
    # its proxy with a different series. For 1h the strategy/proxy are identical.
    prices.mkdir(parents=True)
    handler = get_datahandler(prices, "feather")
    handler.ohlcv_store(pair, tf, bars, CandleType.FUTURES if swap else CandleType.SPOT)
    if swap:
        if tf != "1h":
            handler.ohlcv_store(pair, "1h", frames["1h"], CandleType.FUTURES)
        handler.ohlcv_store(pair, "1h", frames["funding"], CandleType.FUNDING_RATE)
    cfg_name = "futures" if swap else "spot_usdt"
    userdir = create_userdata_dir(str(userdir), create_dir=True)
    argv = [
        "backtesting",
        "-c",
        str(EXAMPLES / f"config_deribit_{cfg_name}.json"),
        "--strategy-path",
        str(EXAMPLES / "strategies"),
        "--userdir",
        str(userdir),
        "--datadir",
        str(prices),
        "--cache",
        "none",
        "--timerange",
        "20261202-20261205",
        "--export",
        "none",
        "--timeframe",
        tf,
    ]
    config = setup_optimize_configuration(Arguments(argv).get_parsed_arg(), RunMode.BACKTEST)
    config["exchange"]["pair_whitelist"] = [pair]
    config["fee"] = market["taker"]
    with offline_exchange(config, [market]) as exchange:
        if tf == "4h":
            try:
                exchange.validate_timeframes("4h")
            except ConfigurationError:
                pass
            else:
                raise ValueError(
                    "4h unexpectedly advertised as native; reverify the input contract"
                )
        else:
            exchange.validate_timeframes(tf)
        engine = Backtesting(config, exchange=exchange)
        try:
            data, timerange = engine.load_bt_data()
            strat = engine.strategylist[0]
            if strat.startup_candle_count != WARMUP or engine.timeframe != tf:
                raise ValueError("strategy warmup or timeframe changed unexpectedly")
            bounds = verify_loaded(engine, data[pair], frames, pair, tf)
            if engine.backtest_one_strategy(strat, data, timerange) != bounds:
                raise ValueError(
                    "strategy clock does not match the original native evaluation bars"
                )
            res = engine.all_bt_content[strat.get_strategy_name()]
            trades = [
                verify_trade(t, market, config["stake_amount"], config["fee"])
                for t in LocalTrade.bt_trades
            ]
            if abs(res["final_balance"] - (1000 + sum(t["profit_abs"] for t in trades))) > 1e-6:
                raise ValueError("final wallet does not reconcile with completed trades")
            if any(
                not START <= int(t.open_date_utc.timestamp() * 1000) < END
                or int(t.close_date_utc.timestamp() * 1000) >= END
                for t in LocalTrade.bt_trades
            ):
                raise ValueError("simulated trade escaped the fixed evaluation window")
            return (
                trades,
                res["final_balance"],
                warmup,
                {
                    "native_or_derived_phase_ms": int(bars.date.iloc[0].timestamp() * 1000)
                    % (seconds(tf) * 1000),
                    "history_loader": "default Freqtrade file load; all timestamps/OHLCV verified",
                    "evaluation_first_open_utc": bounds[0].isoformat(),
                    "evaluation_last_open_utc": bounds[1].isoformat(),
                },
            )
        finally:
            Backtesting.cleanup()


def prepare_market(source, manifest, instrument, pair):
    import pandas as pd

    from tests.deribit_replay import derive_four_hours

    swap = ":" in pair
    frames, failures, hashes = {}, {}, {}
    for series in (s for s in (*INTERVALS, "funding") if s != "4h" and (s != "funding" or swap)):
        try:
            frames[series] = frame_for(source, manifest, instrument, series)
            hashes[series] = manifest["sets"][f"{instrument}/{series}"]["sha256"]
        except (OSError, KeyError, ValueError) as error:
            failures[series] = str(error)
    if "1h" in frames:
        frames["4h"] = derive_four_hours(frames["1h"], asof=pd.Timestamp(END, unit="ms", tz="UTC"))
        hashes["4h"] = hashes["1h"]
    else:
        failures["4h"] = "no verified hourly source: " + failures.get("1h", "missing")
    try:
        market = decode_market(source, manifest, instrument, pair)
    except (OSError, KeyError, ValueError) as error:
        failures["metadata"] = str(error)
        market = {}
    return frames, failures, hashes, market


def market_rows(source, dest, manifest, instrument, pair):
    from freqtrade.exceptions import OperationalException

    frames, failures, hashes, market = prepare_market(source, manifest, instrument, pair)
    swap = ":" in pair
    dirs = ("long", "short") if swap else ("long",)
    base = dest / instrument
    for tf in INTERVALS:
        meta = {
            "pair": pair,
            "timeframe": tf,
            "source": "derived from observed UTC hours" if tf == "4h" else "native observed",
            "price_input_sha256": hashes.get(tf),
            "funding_input_sha256": hashes.get("funding") if swap else None,
        }
        needed = [tf, "metadata"] + (["funding", "1h"] if swap else [])
        gaps = {k: failures[k] for k in needed if k in failures}
        if gaps:
            for direction in dirs:
                yield dict(
                    meta,
                    direction=direction,
                    result="BLOCKED",
                    outcome="MISSING_INPUT",
                    reason=str(gaps),
                )
            continue
        try:
            trades, balance, warmup, clock = run_engine(
                pair, tf, market, base / tf / "prices", frames, base / tf / "userdir"
            )
        except InsufficientWarmup as error:
            for direction in dirs:
                yield dict(
                    meta,
                    direction=direction,
                    result="BLOCKED",
                    outcome="INSUFFICIENT_WARMUP",
                    reason=str(error),
                )
            continue
        except (OSError, KeyError, ArithmeticError, ValueError, OperationalException) as error:
            for direction in dirs:
                yield dict(
                    meta,
                    direction=direction,
                    result="FAIL",
                    outcome="ENGINE_OR_VALIDATION_ERROR",
                    reason=str(error),
                )
            continue
        for direction in dirs:
            side = [t for t in trades if t["direction"] == direction]
            natural = [t for t in side if t["exit_reason"] != "force_exit"]
            outcome = "OBSERVED_TRADES" if natural else "FORCED_END_ONLY" if side else "NO_TRADES"
            yield dict(
                meta,
                direction=direction,
                result="PASS" if natural else "BLOCKED",
                outcome=outcome,
                execution="COMPLETED",
                **clock,
                warmup_observations=warmup,
                all_directions_wallet=balance,
                model_fee=market["taker"],
                trades=side,
                natural_trades=len(natural),
                forced_trades=len(side) - len(natural),
            )


def replay_grid(source, dest):
    require_guard()
    manifest_bytes = (source / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest["replay_from_ms"], manifest["end_exclusive_ms"]) != (START, END):
        raise ValueError("Unexpected fixed evaluation window")
    if dest.is_relative_to(source) or dest.is_relative_to(EXAMPLES.parents[1]):
        raise ValueError("output must be outside both the input tree and repository")
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    # No public price series is expected for the exchange's routed books.
    for base in BASES:
        for tf in INTERVALS:
            rows.append(
                {
                    "pair": f"{base}/USDC",
                    "direction": "long",
                    "timeframe": tf,
                    "result": "BLOCKED",
                    "outcome": "ROUTED_HISTORY_UNAVAILABLE",
                    "execution": "NOT_RUN",
                    "reason": "No routed spot chart history or supplied archive.",
                }
            )
    for instrument, pair in [("BTC_USDT", "BTC/USDT")] + [
        (f"{b}_USDC-PERPETUAL", f"{b}/USDC:USDC") for b in BASES
    ]:
        rows.extend(market_rows(source, dest, manifest, instrument, pair))
        print(
            instrument, dict(Counter(r["outcome"] for r in rows if r["pair"] == pair)), flush=True
        )
    for row in rows:
        row["case_id"] = "/".join(("observed", row["pair"], row["direction"], row["timeframe"]))
    if len({r["case_id"] for r in rows}) != 169:
        raise ValueError("incomplete observed-grid ledger")
    with (dest / "observed-grid.jsonl").open("x") as out:
        for row in rows:
            out.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    summary = {
        "input_manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "total_contexts": len(rows),
        "evaluation_utc": "[2026-12-02, 2026-12-05)",
        "counts": dict(Counter(r["outcome"] for r in rows)),
        "trade_total": sum(len(r.get("trades", [])) for r in rows),
        "natural_exits": sum(r.get("natural_trades", 0) for r in rows),
        "forced_exits": sum(r.get("forced_trades", 0) for r in rows),
        "note": (
            "Public prices and hourly funding are observed. Fills, fee schedule and risk "
            "are simulated. No-trade outcomes and forced exits do not prove sizing. "
            "This is not the 16-bot archive."
        ),
    }
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return int(
        any(
            r["outcome"] in ("ENGINE_OR_VALIDATION_ERROR", "MISSING_INPUT", "INSUFFICIENT_WARMUP")
            for r in rows
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input_directory", type=Path)
    ap.add_argument("new_output_directory", type=Path)
    a = ap.parse_args()
    raise SystemExit(replay_grid(a.input_directory.resolve(), a.new_output_directory.resolve()))
