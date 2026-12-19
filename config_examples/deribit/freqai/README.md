# Deribit FreqAI PPO: simulation examples

These examples are for testing the integration, not choosing a strategy or assessing profitability. Both configs are credential-free, set `dry_run` to `true`, start stopped, and do not enable order submission to Deribit. Use the simulation-only checkout.

| Config | Tested market | Strategy | PPO environment |
| --- | --- | --- | --- |
| `config_spot.json` | Native spot `BTC/USDT` | `DeribitFreqaiSpot` | `DeribitSpotPPO`: 0 neutral, 1 enter long, 2 exit long. No short training or signals. |
| `config_perpetual.json` | Isolated linear perpetual `BTC/USDC:USDC` | `DeribitFreqaiPerpetual` | Stock `ReinforcementLearner`: 0 neutral, 1/2 enter/exit long, 3/4 enter/exit short. |

## Data and dependencies

Use the Python environment with Freqtrade's FreqAI RL dependencies. The verification environment used Python 3.13.5, CPU Torch 2.15.0, Stable Baselines3 2.9.2 and the checkout's CCXT 4.5.98. Do not change your installed trading bot's environment to run these samples. See [FreqAI's official RL guide](https://www.freqtrade.io/en/stable/freqai-reinforcement-learning/) for environment setup.

Through the [Deribit downloader](../README.md), prepare native `5m` spot candles in one local data directory, and native `5m` futures candles, native `1h` futures candles, and `1h` realized funding in another. The hourly traded futures prices are a proxy, not historical exchange mark prices. This example uses `5m` as the strategy/feature interval. It does not claim FreqAI verification on all the intervals supported by the downloader.

The verified history starts on 2026-11-30 UTC, before the sample test dates. Supply enough continuous candles for `train_period_days` and indicator warm-up before your chosen backtest timerange. Coinbase-routed Deribit spot is not a direct native history source. Do not substitute synthetic candles into an observed run or fill missing funding with zero to make a test pass.

## Run each backtest

From the checkout root, use separate fresh user directories. Replace `deribit-data/spot` and `deribit-data/perp` with your verified Feather directories. The two-day timerange below leaves three prior days for training. Use a closed end date. On PowerShell, put each command on one line and omit the Bash continuation backslashes.

```sh
mkdir -p rl-run/spot rl-run/perpetual
python -m freqtrade backtesting \
  --config config_examples/deribit/freqai/config_spot.json \
  --strategy-path config_examples/deribit/freqai/strategies \
  --freqaimodel-path config_examples/deribit/freqai/freqaimodels \
  --strategy DeribitFreqaiSpot --freqaimodel DeribitSpotPPO \
  --userdir rl-run/spot --datadir deribit-data/spot \
  --timerange 20261205-20261207 --cache none
python -m freqtrade backtesting \
  --config config_examples/deribit/freqai/config_perpetual.json \
  --strategy-path config_examples/deribit/freqai/strategies \
  --freqaimodel-path config_examples/deribit/freqai/freqaimodels \
  --strategy DeribitFreqaiPerpetual --freqaimodel ReinforcementLearner \
  --userdir rl-run/perpetual --datadir deribit-data/perp \
  --timerange 20261205-20261207 --cache none
```

A standard invocation may load public Deribit market definitions. For verification, reviewed public definitions were replayed locally while an OS guard blocked all network requests. Check for a completed training message, saved model and valid predictions; a CLI exit code on its own does not prove training succeeded. Do not load a model archive from an untrusted source.

## Interpreting results

- The examples use the stock educational reward. RL training is a simplified environment; funding, fills, leverage and liquidation in Freqtrade's simulation are not guaranteed to match the training environment or execution on the exchange.
- `add_state_info` must be false for backtesting. A separate dry-run model can train and infer with position, profit and trade duration as state. Use a fresh `identifier` for a different state flag, feature set, model or action space. Do not move weights between the three-action and five-action policies.
- `drop_ohlc_from_features=true` still requires the documented raw OHLC columns for simulated execution. The patched learner excludes them consistently from the fitted model and from inference. Use a new identifier when changing that option. The examples retain raw OHLC features by default.
- The files do not open a live worker, use account endpoints, or establish a market edge. Leave `dry_run` enabled. A policy may choose only neutral actions, may not produce every possible order, and may lose money in a historical simulation.
