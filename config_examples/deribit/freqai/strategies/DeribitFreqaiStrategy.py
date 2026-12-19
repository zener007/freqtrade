"""Educational Deribit PPO strategy, for backtesting and dry-run only."""

import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import IStrategy


class DeribitFreqaiSpot(IStrategy):
    """Signal adapter for the three-action long-only model."""

    timeframe = "5m"
    startup_candle_count = 60
    process_only_new_candles = True
    can_short = False
    minimal_roi = {}
    stoploss = -0.15

    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int, **kwargs):
        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
        return dataframe

    def feature_engineering_expand_basic(self, dataframe: DataFrame, **kwargs):
        dataframe["%-pct-change"] = dataframe["close"].pct_change()
        dataframe["%-raw_volume"] = dataframe["volume"]
        return dataframe

    def feature_engineering_standard(self, dataframe: DataFrame, **kwargs):
        dataframe["%-day_of_week"] = dataframe["date"].dt.day_of_week
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour
        for column in ("open", "high", "low", "close"):
            dataframe[f"%-raw_{column}"] = dataframe[column]
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame, **kwargs):
        dataframe["&-action"] = 0
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return self.freqai.start(dataframe, metadata, self)

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        eligible = dataframe["do_predict"] == 1
        actions = dataframe["&-action"]
        dataframe.loc[eligible & (actions == 1), ["enter_long", "enter_tag"]] = (1, "ppo-long")
        if self.can_short:
            dataframe.loc[eligible & (actions == 3), ["enter_short", "enter_tag"]] = (
                1,
                "ppo-short",
            )
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        eligible = dataframe["do_predict"] == 1
        actions = dataframe["&-action"]
        dataframe.loc[eligible & (actions == 2), "exit_long"] = 1
        if self.can_short:
            dataframe.loc[eligible & (actions == 4), "exit_short"] = 1
        return dataframe


class DeribitFreqaiPerpetual(DeribitFreqaiSpot):
    """Signal adapter for the stock five-action model in isolated perpetual simulations."""

    can_short = True
