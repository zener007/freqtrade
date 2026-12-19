"""Protect FreqAI's execution-price and serialized feature-list boundary."""

from types import SimpleNamespace

import pandas as pd
import pytest

from freqtrade.exceptions import OperationalException
from freqtrade.freqai.prediction_models.ReinforcementLearner import ReinforcementLearner


@pytest.mark.parametrize("pair", ["BTC/USDT", "BTC/USDC:USDC"])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("drop", [False, True])
def test_raw_ohlc_training_inference_parity(pair, legacy, drop):
    learner = object.__new__(ReinforcementLearner)
    learner.config = {"timeframe": "5m"}
    learner.rl_config = {"drop_ohlc_from_features": drop}
    candle_keys = [
        f"%-{pair.replace(':', '')}raw_{column}_5m" if legacy else f"%-raw_{column}"
        for column in ["open", "low", "high", "close"]
    ]
    features = [*candle_keys, "%-rsi"]
    dk = SimpleNamespace(pair=pair, training_features_list=features)
    train_frame = pd.DataFrame([[100.0, 99.0, 102.0, 101.0, 50.0]], columns=features)
    test_frame = pd.DataFrame([[101.0, 99.0, 105.0, 103.0, 52.0]], columns=features)
    frames = {"train_features": train_frame, "test_features": test_frame}

    train_prices, test_prices = learner.build_ohlc_price_dataframes(frames, pair, dk)
    assert train_prices.columns.tolist() == ["open", "low", "high", "close"]
    assert train_prices.iloc[0].tolist() == [100.0, 99.0, 102.0, 101.0]
    assert test_prices.iloc[0].tolist() == [101.0, 99.0, 105.0, 103.0]
    assert features == candle_keys + ["%-rsi"]
    assert train_frame.columns.tolist() == test_frame.columns.tolist() == features

    expected = ["%-rsi"] if drop else features
    assert frames["train_features"].columns.tolist() == expected
    assert frames["test_features"].columns.tolist() == expected
    assert dk.training_features_list == expected
    # Real inference first selects saved training_features_list and then calls this helper.
    inference = learner.drop_ohlc_from_df(test_frame.loc[:, dk.training_features_list], dk)
    assert inference.columns.tolist() == expected


def test_incomplete_raw_ohlc_yields_actionable_error():
    pair = "BTC/USDC:USDC"
    learner = object.__new__(ReinforcementLearner)
    learner.config = {"timeframe": "5m"}
    learner.rl_config = {"drop_ohlc_from_features": True}
    partial = pd.DataFrame({"%-raw_open": [100.0], "%-raw_close": [101.0], "%-rsi": [51]})
    dk = SimpleNamespace(pair=pair, training_features_list=partial.columns.tolist())
    with pytest.raises(OperationalException, match="feature_engineering_standard"):
        learner.build_ohlc_price_dataframes(
            {"train_features": partial, "test_features": partial}, pair, dk
        )


@pytest.mark.parametrize("drop", [False, True])
def test_cached_feature_identity_compares_effective_policy_inputs(drop):
    learner = object.__new__(ReinforcementLearner)
    learner.config = {"timeframe": "5m"}
    learner.rl_config = {"drop_ohlc_from_features": drop}
    supplied = ["%-raw_open", "%-raw_low", "%-raw_high", "%-raw_close", "%-rsi"]
    persisted = ["%-rsi"] if drop else supplied.copy()
    dk = SimpleNamespace(
        pair="BTC/USDT",
        training_features_list=supplied,
        data={"training_features_list": persisted},
    )
    learner.check_if_feature_list_matches_strategy(dk)
    assert supplied == ["%-raw_open", "%-raw_low", "%-raw_high", "%-raw_close", "%-rsi"]
    assert dk.training_features_list == persisted
    assert dk.data["training_features_list"] is persisted

    learner.rl_config["drop_ohlc_from_features"] = not drop
    dk.training_features_list = supplied
    with pytest.raises(OperationalException, match="pretrained model"):
        learner.check_if_feature_list_matches_strategy(dk)

    learner.rl_config["drop_ohlc_from_features"] = drop
    dk.training_features_list = [*supplied[:-1], "%-changed"]
    with pytest.raises(OperationalException, match="different features"):
        learner.check_if_feature_list_matches_strategy(dk)


@pytest.mark.parametrize(
    "profile,pair,supports_short,model_class",
    [
        ("spot", "BTC/USDT", False, "DeribitSpotPPO"),
        ("perpetual", "BTC/USDC:USDC", True, "ReinforcementLearner"),
    ],
)
def test_sample_ppo_configs_pass_real_cli_and_strategy_validation(
    tmp_path, profile, pair, supports_short, model_class
):
    from freqtrade.commands import Arguments
    from freqtrade.commands.optimize_commands import setup_optimize_configuration
    from freqtrade.configuration import validate_config_consistency
    from freqtrade.enums import RunMode
    from freqtrade.resolvers import StrategyResolver

    example = "config_examples/deribit/freqai"
    args = Arguments(
        [
            "backtesting",
            "--config",
            f"{example}/config_{profile}.json",
            "--strategy-path",
            f"{example}/strategies",
            "--freqaimodel-path",
            f"{example}/freqaimodels",
            "--userdir",
            str(tmp_path),
            "--timerange",
            "20261205-20261207",
        ]
    ).get_parsed_arg()
    config = setup_optimize_configuration(args, RunMode.BACKTEST)
    strategy = StrategyResolver.load_strategy(config)
    validate_config_consistency(config)
    assert config["dry_run"] is True and config["initial_state"] == "stopped"
    assert config["exchange"]["pair_whitelist"] == [pair]
    assert config["freqaimodel"] == model_class and strategy.can_short is supports_short
    assert config["freqai"]["rl_config"]["add_state_info"] is False
