"""Dry wallet (DB-driven) and separately isolated, fabricated position reconciliation."""

from decimal import Decimal

import pytest

from freqtrade.persistence import Trade
from freqtrade.wallets import Wallets
from tests.deribit_bot_helpers import (
    BTC_PERP,
    BTC_SPOT,
    make_trade,
    order_record,
    simulation_config,
)
from tests.deribit_helpers import market, offline_exchange


@pytest.mark.parametrize("short", [False, True], ids=["long", "short"])
@pytest.mark.parametrize("leverage", [1, 3])
def test_deribit_dry_wallet_coin_not_contracts(
    default_conf_usdt, init_persistence, short, leverage
):
    cfg = simulation_config(default_conf_usdt, BTC_PERP)
    with offline_exchange(cfg, [market(BTC_PERP, contract_size=0.0001, step=0.0001)]) as ex:
        wallet = Wallets(cfg, ex)
        assert wallet.get_free("USDC") == 1000
        trade = make_trade(ex, BTC_PERP, short=short, leverage=leverage)
        entry = order_record(ex, trade, side=trade.entry_side, quantity=0.001, order_id="entry")
        trade.orders.append(entry)
        Trade.session.add(trade)
        trade.update_trade(entry)
        wallet.update()
        position = wallet.get_all_positions()[BTC_PERP]
        assert position.position == 0.001
        assert position.side == ("short" if short else "long")
        assert position.collateral == pytest.approx(60 / leverage)
        assert wallet.get_free("USDC") == pytest.approx(1000 - 60 / leverage)
        partial = order_record(ex, trade, side=trade.exit_side, quantity=0.0004, order_id="part")
        trade.orders.append(partial)
        trade.update_trade(partial)
        wallet.update()
        assert wallet.get_owned(BTC_PERP, "BTC") == 0.0006
        assert wallet.get_free("USDC") == pytest.approx(1000 - 36 / leverage)


@pytest.mark.parametrize("fee_in_base", [True, False], ids=["base-fee", "quote-fee"])
def test_deribit_spot_fee_changes_exitable_inventory(
    default_conf_usdt, init_persistence, fee_in_base
):
    cfg = simulation_config(default_conf_usdt, BTC_SPOT)
    with offline_exchange(cfg, [market(BTC_SPOT, step=1e-8)]) as ex:
        trade = make_trade(ex, BTC_SPOT)
        order = order_record(
            ex,
            trade,
            side="buy",
            quantity=0.001,
            order_id="spot",
            base_fee=0.000001 if fee_in_base else 0.0,
        )
        trade.orders.append(order)
        Trade.session.add(trade)
        trade.update_trade(order)
        wallet = Wallets(cfg, ex)
        assert Decimal(str(wallet.get_free("BTC"))) == Decimal(
            "0.000999" if fee_in_base else "0.001"
        )
        assert wallet.get_all_positions() == {}


@pytest.mark.parametrize(
    ("direction", "size", "size_currency", "expected_side"),
    [
        ("buy", 60, 0.001, "long"),
        ("sell", -60, -0.001, "short"),
        ("sell", 60, 0.001, "short"),
        ("buy", 0, 0, None),
        ("buy", 60, 0, None),
        ("sell", -60, 0.001, None),
        ("none", 60, 0.001, None),
        ("buy", 60, None, None),
    ],
)
def test_deribit_external_wallet_uses_base_exposure(
    default_conf_usdt,
    init_persistence,
    monkeypatch,
    caplog,
    direction,
    size,
    size_currency,
    expected_side,
):
    cfg = simulation_config(default_conf_usdt, BTC_PERP)
    m = market(BTC_PERP)
    with offline_exchange(cfg, [m]) as ex:
        wallet = Wallets(cfg, ex)
        raw = {
            "instrument_name": m["id"],
            "average_price": 60000,
            "direction": direction,
            "size": size,
            "leverage": 3,
            "initial_margin": 20,
            "floating_profit_loss": 0,
        }
        if size_currency is not None:
            raw["size_currency"] = size_currency
        seen = []

        def positions(params):
            seen.append("positions")
            return {"result": [raw]}

        def balances(params):
            seen.append("balances")
            return {
                "result": {
                    "summaries": [
                        {
                            "currency": "USDC",
                            "available_funds": "980",
                            "maintenance_margin": "20",
                            "equity": "1000",
                        },
                        {
                            "currency": "USDT",
                            "available_funds": "2",
                            "maintenance_margin": "0",
                            "equity": "2",
                        },
                    ]
                }
            }

        with monkeypatch.context() as mp:
            mp.setattr(ex._api, "privateGetGetPositions", positions)
            mp.setattr(ex._api, "privateGetGetAccountSummaries", balances)
            # Only change this already-isolated exchange object's branch, never bot/config.
            mp.setitem(ex._config, "dry_run", False)
            wallet._update_live()
        assert seen == ["balances", "positions"] and cfg["dry_run"]
        assert wallet.get_free("USDT") == 2 and wallet.get_free("USDC") == 980
        assert wallet.get_total("USDC") == 1000
        if expected_side:
            pos = wallet.get_all_positions()[BTC_PERP]
            assert (pos.position, pos.side, pos.collateral, pos.leverage) == (
                0.001,
                expected_side,
                20,
                3,
            )
            assert wallet.get_owned(BTC_PERP, "BTC") == 0.001
        else:
            assert BTC_PERP not in wallet.get_all_positions()
            assert wallet.get_owned(BTC_PERP, "BTC") == 0
            if size:
                assert "ambiguous" in caplog.text.lower()
