"""Educational signals for the offline Deribit examples; not a profitability model."""

from datetime import datetime

import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import IStrategy


class DeribitSampleStrategy(IStrategy):
    """Buy a pullback as RSI recovers in an uptrend; exit at the middle band."""

    INTERFACE_VERSION = 3
    timeframe = "5m"
    startup_candle_count = 200
    can_short = False
    minimal_roi = {}
    stoploss = -0.10
    use_exit_signal = True
    process_only_new_candles = True

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        bands = ta.BBANDS(dataframe, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        dataframe["lower"] = bands["lowerband"]
        dataframe["middle"] = bands["middleband"]
        dataframe["upper"] = bands["upperband"]
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        dataframe["ema"] = ta.EMA(dataframe, timeperiod=50)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        last_close = dataframe["close"].shift(1)
        last_rsi = dataframe["rsi"].shift(1)
        active = dataframe["volume"] > 0
        long_signal = (
            active
            & (dataframe["close"] > dataframe["ema"])
            & (last_close <= dataframe["lower"].shift(1))
            & (dataframe["rsi"] > last_rsi)
        )
        dataframe["enter_long"] = long_signal.astype(int)
        if self.can_short:
            short_signal = (
                active
                & (dataframe["close"] < dataframe["ema"])
                & (last_close >= dataframe["upper"].shift(1))
                & (dataframe["rsi"] < last_rsi)
            )
            dataframe["enter_short"] = short_signal.astype(int)
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        active = dataframe["volume"] > 0
        last_close = dataframe["close"].shift(1)
        last_middle = dataframe["middle"].shift(1)
        dataframe["exit_long"] = (
            active & (last_close <= last_middle) & (dataframe["close"] > dataframe["middle"])
        ).astype(int)
        if self.can_short:
            dataframe["exit_short"] = (
                active & (last_close >= last_middle) & (dataframe["close"] < dataframe["middle"])
            ).astype(int)
        return dataframe


class DeribitSampleFuturesStrategy(DeribitSampleStrategy):
    """Same signals, both directions, with an explicit 1x simulation leverage."""

    can_short = True

    def leverage(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_leverage: float,
        max_leverage: float,
        entry_tag: str | None,
        side: str,
        **kwargs,
    ) -> float:
        return min(1.0, max_leverage)
