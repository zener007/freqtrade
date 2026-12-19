"""Record a small, fixed public dataset. No account, private methods or order paths.

This public-only preparation program is intentionally separate from the offline replay.
Run with standard Python; it writes only inside a NEW destination directory.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, build_opener


START = 1796083200000  # 2026-12-01 00:00 UTC
END = 1796428800000  # 2026-12-05 00:00 UTC, exclusive
INSTRUMENTS = ("BTC_USDT", "BTC_USDC-PERPETUAL", "ETH_USDC-PERPETUAL")
PUBLIC = "https://www.deribit.com/api/v2/public/"
METHODS = {"get_instrument", "get_tradingview_chart_data", "get_funding_rate_history"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError(f"Public data source attempted a redirect (HTTP {code})")


def public_read(method, params):
    if method not in METHODS or params.get("instrument_name") not in INSTRUMENTS:
        raise ValueError("Only the fixed public capture inventory is allowed.")
    url = PUBLIC + method + "?" + urlencode(params)
    time.sleep(0.6)
    with build_opener(NoRedirect()).open(url, timeout=25) as response:
        payload = response.read(2_000_001)
    if len(payload) > 2_000_000:
        raise ValueError("Response exceeds bounded capture size.")
    body = json.loads(payload)
    if body.get("error") or "result" not in body:
        raise ValueError(f"Unusable public response: {body.get('error')}")
    return body["result"], {"url": url, "response_sha256": hashlib.sha256(payload).hexdigest()}


def write_json(dest, name, data):
    body = (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    with (dest / name).open("xb") as file:
        file.write(body)
    return {"file": name, "sha256": hashlib.sha256(body).hexdigest()}


def charts(fetch, instrument, minutes):
    size = minutes * 60_000
    output = []
    for first in range(START, END, size * 900):
        last = min(END, first + size * 900)
        page = fetch(
            "get_tradingview_chart_data",
            instrument_name=instrument,
            start_timestamp=first,
            end_timestamp=last - 1,
            resolution=str(minutes),
        )
        if page.get("status") != "ok":
            raise ValueError(f"Chart reports {page.get('status')}")
        for row in zip(
            *(page[k] for k in ("ticks", "open", "high", "low", "close", "volume")), strict=True
        ):
            ts, o, h, lo, c, volume = row
            if not (first <= ts < last and 0 < lo <= min(o, c) <= max(o, c) <= h and volume >= 0):
                raise ValueError(f"Unexpected OHLCV row at {ts}")
            output.append(row)
    if [r[0] for r in output] != list(range(START, END, size)):
        raise ValueError("Nonconsecutive, overlapping or incomplete observed candle series.")
    return output


def funding(fetch, instrument):
    rows = fetch(
        "get_funding_rate_history",
        instrument_name=instrument,
        start_timestamp=START - 3_600_000,  # Public funding endpoint excludes its start.
        end_timestamp=END - 1,
    )
    data = sorted(
        (
            [r["timestamp"], float(r["interest_1h"]), float(r["interest_8h"])]
            for r in rows
            if START <= r["timestamp"] < END
        ),
        key=lambda r: r[0],
    )
    if [r[0] for r in data] != list(range(START, END, 3_600_000)):
        raise ValueError("Incomplete hourly funding; no imputation is permitted.")
    return data


def capture(dest):
    dest = dest.resolve()
    if dest.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Choose a new capture directory outside the checkout.")
    dest.mkdir(parents=True, exist_ok=False)
    catalog = {"from_ms": START, "end_exclusive_ms": END, "sets": {}, "requests": []}

    def fetch(method, **params):
        result, audit = public_read(method, params)
        catalog["requests"].append(audit)
        return result

    def save(key, name, callback):
        try:
            data = callback()
            catalog["sets"][key] = {"status": "PASS", **write_json(dest, name, data)}
        except (OSError, ValueError, KeyError, TypeError) as error:
            catalog["sets"][key] = {"status": "BLOCKED", "error": str(error)}
        print(key, catalog["sets"][key]["status"], flush=True)

    for name in INSTRUMENTS:

        def instrument(name=name):
            row = fetch("get_instrument", instrument_name=name)
            if row["instrument_name"] != name or row["is_active"] is not True:
                raise ValueError("Instrument was not returned active.")
            return row

        save(f"{name}/metadata", f"{name}-instrument.json", instrument)
        save(f"{name}/5m", f"{name}-5m.json", lambda name=name: charts(fetch, name, 5))
        if name.endswith("-PERPETUAL"):
            save(f"{name}/1h", f"{name}-1h.json", lambda name=name: charts(fetch, name, 60))
            save(f"{name}/funding", f"{name}-funding.json", lambda name=name: funding(fetch, name))

    write_json(dest, "manifest.json", catalog)
    return int(any(x["status"] != "PASS" for x in catalog["sets"].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    raise SystemExit(capture(parser.parse_args().new_directory))
