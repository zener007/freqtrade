"""Stock PPO and its educational reward, with a long-only action space."""

from freqtrade.exceptions import OperationalException
from freqtrade.freqai.prediction_models.ReinforcementLearner import ReinforcementLearner
from freqtrade.freqai.RL.Base3ActionRLEnv import Base3ActionRLEnv


class DeribitSpotPPO(ReinforcementLearner):
    """Restrict both training and trading signals to the documented spot actions."""

    class MyRLEnv(Base3ActionRLEnv):
        def __init__(self, **kwargs):
            if kwargs.get("can_short"):
                raise OperationalException("DeribitSpotPPO requires a long-only strategy.")
            super().__init__(**kwargs)

        def calculate_reward(self, action: int) -> float:
            # Both stock environments assign 0 to neutral and 1/2 to long in/out.
            # Do not alter the stock benchmark's reward or expose short actions.
            return ReinforcementLearner.MyRLEnv.calculate_reward(self, action)
