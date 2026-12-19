"""Deribit response units must survive restarts and duplicate exchange updates."""

from decimal import Decimal

import ccxt
import pytest

from freqtrade.persistence import Trade, init_db
from tests.deribit_bot_helpers import BTC_PERP, make_trade, order_record, simulation_config
from tests.deribit_helpers import market, offline_exchange


@pytest.mark.parametrize("short", [False, True], ids=["long", "short"])
@pytest.mark.parametrize("leverage", [1, 3])
def test_deribit_partial_exit_reloaded(default_conf_usdt, tmp_path, short, leverage):
    cfg = simulation_config(default_conf_usdt, BTC_PERP)
    cfg["db_url"] = f"sqlite:///{tmp_path / 'units.sqlite'}"
    init_db(cfg["db_url"])
    raw_market = market(BTC_PERP, contract_size=0.0001, step=0.0001)
    with offline_exchange(cfg, [raw_market]) as ex:
        trade = make_trade(ex, BTC_PERP, short=short, leverage=leverage)
        entry = order_record(ex, trade, side=trade.entry_side, quantity="0.001", order_id="e")
        trade.orders.append(entry)
        Trade.session.add(trade)
        trade.update_trade(entry)
        assert Decimal(str(trade.amount)) == Decimal("0.001")
        assert trade.stake_amount == pytest.approx(60 / leverage)

        sale = order_record(ex, trade, side=trade.exit_side, quantity="0.0004", order_id="p")
        trade.orders.append(sale)
        trade.update_trade(sale)
        trade_id = trade.id
        assert [o.safe_cost for o in trade.orders] == [60, 24]
        Trade.session.remove()  # Force a genuine second SQLAlchemy session and independent read.
        restored = Trade.session.get(Trade, trade_id)
        assert restored is not trade
        assert restored.contract_size == 1 and raw_market["contractSize"] == 0.0001
        assert restored.amount_precision == 0.0001 and restored.precision_mode == ccxt.TICK_SIZE
        assert restored.is_short is short and restored.leverage == leverage
        assert Decimal(str(restored.amount)) == Decimal("0.0006")
        assert restored.stake_amount == pytest.approx(36 / leverage)
        assert len(restored.orders) == 2
        # Repeating a previously seen update must not consume this fill twice.
        restored.recalc_trade_from_orders()
        assert Decimal(str(restored.amount)) == Decimal("0.0006")
        last = order_record(
            ex, restored, side=restored.exit_side, quantity=restored.amount, order_id="x"
        )
        restored.orders.append(last)
        restored.update_trade(last)
        assert not restored.is_open
        assert [o.safe_filled for o in restored.orders] == [0.001, 0.0004, 0.0006]
        assert restored.close_profit_abs == pytest.approx(0.0, abs=1e-9)
