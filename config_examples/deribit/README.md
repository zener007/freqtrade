# Deribit: simulation examples

These examples run Freqtrade with a simulated wallet. They do not place orders, open an exchange account, or require a key. Use a **new output directory** on every replay. Do not point these examples at a historical bot database. No migration of open trades stored with an older contract multiplier is supplied.

| Config | Markets | Strategy |
| --- | --- | --- |
| `config_deribit_spot.json` | BTC, ETH, SOL, XRP against USDC | Long only. These spot books were Coinbase-routed in the public snapshot. Deribit does **not** supply their candle or trade history. |
| `config_deribit_spot_usdt.json` | BTC/USDT | Long only, native Deribit spot. USDT stake/wallet. |
| `config_deribit_futures.json` | BTC, ETH, SOL, XRP linear USDC perpetuals (e.g. `BTC/USDC:USDC`) | Long and short, 1× simulated isolated leverage. |

The 5-minute example strategy uses a 50-period EMA, RSI and Bollinger Bands, with 200 candles of warm-up. The wallet starts at 1,000 units of the stake currency and each entry requests 50. Entries and exits use limit GTC; stops are bot-managed. API server and Telegram sections are omitted (disabled); webhooks and external consumers are off. There are no credentials, workers or remote-control services to configure. The sample rules are illustrative, not optimized or expected to produce trades in every window.

## Reproduce from a clean checkout

Use the clone's pinned runtime and test dependencies (including its local `ft_client`). The following commands assume Bash on Linux with `libseccomp.so.2`; on Windows, use a Linux/WSL environment that supports the guard. The guard refuses to run when it cannot block IP sockets. Start in the repository root after installing the dependencies in `.venv`:

```bash
REPO="$(pwd -P)"
PY="$REPO/.venv/bin/python"
EX="$REPO/config_examples/deribit"
GUARD="$REPO/tests/deribit_run_offline.py"
OUT="$(mktemp -d)"
mkdir "$OUT/user"
cd "$OUT"                       # no pre-existing user_data or config.json
```

To inspect the checked-in configs without contacting an exchange, use the program's config command. Start with a clean environment, not an inherited Freqtrade configuration:

```bash
for cfg in spot spot_usdt futures; do
  env -i PATH="$PATH" HOME="$OUT" PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="$REPO:$REPO/ft_client" "$PY" -B -m freqtrade show-config \
    --config "$EX/config_deribit_${cfg}.json" --userdir "$OUT/user"
done
```

To exercise discovery and the actual CLI handlers **without** network access:

```bash
"$PY" "$GUARD" -- -m pytest -q -p no:cacheprovider tests/commands/test_deribit_examples.py
```

Those tests run `list-exchanges --search deribit`, `list-pairs --quote USDC --print-json` (or `USDT`), and `list-timeframes --one-column` against the example configs. They use local instrument replies instead of querying Deribit. The same suite resolves both sample classes and checks that an unsafe merged dry-run override is refused before clients are created. A generic unsupported-exchange warning is expected: Deribit is **not** on Freqtrade's official support list.

## Prepare a small public sample, then replay it offline

Preparation is the **only networked** step below. It queries an allowlist of three unauthenticated public methods for a fixed range, **2026-12-01 00:00 through 2026-12-05 00:00 UTC (end exclusive)**. It never fetches routed spot, starts a worker or touches credentials. Capture in advance, or supply a previously captured directory unchanged. Save its manifest and checksums with the results.

```bash
"$PY" -I -B "$EX/capture_public_sample.py" "$OUT/public-inputs"
"$PY" "$GUARD" -- -m config_examples.deribit.replay_public_sample \
  "$OUT/public-inputs" "$OUT/observed-replay"
```

The replay verifies hashes, uses local market metadata with pinned CCXT parsing, stores the observed candles through Freqtrade's data handler, and runs the **real Freqtrade backtester** with each sample strategy. Instruments are native BTC/USDT and the BTC/USDC and ETH/USDC linear perpetuals; only the relevant pair is selected on each run. The price/volume data are observed. Fills, timing of execution, the fixed fee model and portfolio values are simulated. The report lists source counts, exit reasons, funding fees, final balances and missing inputs. The initial day provides indicator warm-up. No minimum trade count or return is assumed; zero trades are not evidence of correct order sizing. The command refuses to overwrite an output tree. An incomplete capture or failed replay exits nonzero; inspect `manifest.json` or `observed-report.json`, rather than treating missing data as a zero rate or a flat price.

The historical CLI download path for native data is tested separately, against recorded/fabricated public replies:

```bash
"$PY" "$GUARD" -- -m pytest -q -p no:cacheprovider \
  tests/exchange/test_deribit.py -k download_command
```

The four USDC spot instruments in the example can be simulated using an authorized external local history or deterministic test candles. **Do not label synthetic candles as observations or use the native BTC/USDT price series as a substitute for BTC/USDC.** Historical access and order routing are distinct.

## Bounded bot replay, backtests and coverage audit

The deterministic suites use test-only tactics to produce known entries and exits. They do not run the example strategy or imply exchange acceptance. Bot-managed stops, internal RPC methods, database reloads, and wire-format tests use process-local fakes only. Do not start a bot service.

```bash
"$PY" "$GUARD" --evidence-dir "$OUT/ledger" -- -m pytest -q -p no:cacheprovider \
  tests/exchange/test_deribit_order_sizing.py \
  tests/freqtradebot/test_deribit_sizing.py \
  tests/optimize/test_deribit_sizing.py
"$PY" "$GUARD" -- -m tests.deribit_replay --input "$OUT/ledger" --output "$OUT/audit"
```

Read the audit's `coverage.json` as well as pytest's exit status. The basic matrix expects 2,704 paired formatting cases, 676 in-process bot trips, and 676 backtests. The matrix alone does not certify the additional failure, stop or restart scenarios. A historical comparison of the old 16-bot collection needs its actual manifest, strategies, data and archived results. Neither the generated matrix nor the three-instrument public sample reproduces that archive.

See [exchange limitations](../../docs/exchanges.md#deribit-simulation-only) for routing, quantity units, funding, price proxies and unsupported markets.
