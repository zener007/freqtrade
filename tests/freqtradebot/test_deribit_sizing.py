"""Real FreqtradeBot order, fill, wallet and persistence paths with no network."""

import hashlib
from decimal import Decimal
from itertools import product

import pytest
import time_machine

from freqtrade.enums import ExitCheckTuple, ExitType
from freqtrade.exchange import timeframe_to_minutes
from freqtrade.persistence import Trade
from tests.deribit_bot_helpers import BTC_PERP, BTC_SPOT, PRICE, create_bot_case, record_bot_roles
from tests.deribit_replay import record_roundtrip, synthetic_bars


CONTEXTS = [
    *((pair, "long") for pair in ("BTC/USDT", "BTC/USDC", "ETH/USDC", "SOL/USDC", "XRP/USDC")),
    *(
        (base + "/USDC:USDC", direction)
        for base, direction in product(("BTC", "ETH", "SOL", "XRP"), ("long", "short"))
    ),
]
INTERVALS = ("1m", "3m", "5m", "10m", "15m", "30m", "1h", "2h", "3h", "4h", "6h", "12h", "1d")
LEGS = list(product(("limit", "market"), repeat=2))


def show_signal(bot, pair, bars, index, side, leg):
    """Inject only finished bars. The real bot/strategy must recognize the signal."""
    frame = bars.iloc[: index + 1].copy()
    frame[f"{leg}_{side}"] = 0
    frame.loc[frame.index[-1], f"{leg}_{side}"] = 1
    bot.dataprovider._set_cached_df(
        pair, bot.config["timeframe"], frame, bot.config["candle_type_def"]
    )


def finish_order(bot, book, trade, kind, *, phase, price=PRICE):
    order = trade.orders[-1]
    assert order.order_type == kind
    if kind == "limit":
        assert order.ft_is_open and order.filled == 0, f"{phase}: limit must rest first"
        book.set_side(order.side, price=price)
        assert not bot.update_trade_state(trade, order.order_id)
    assert not order.ft_is_open and order.safe_filled == order.safe_amount
    assert order.safe_price == price, f"{phase}: unexpected fill"
    return order


@pytest.mark.parametrize(("pair", "direction"), CONTEXTS)
@pytest.mark.parametrize("timeframe", INTERVALS)
@pytest.mark.parametrize(("entry", "exit_"), LEGS)
def test_bot_roundtrip(default_conf_usdt, monkeypatch, pair, direction, timeframe, entry, exit_):
    bars = synthetic_bars(timeframe)
    with time_machine.travel(bars.date.iloc[0].to_pydatetime(), tick=False) as clock:
        with create_bot_case(
            default_conf_usdt, pair, monkeypatch, timeframe=timeframe, entry=entry, exit_=exit_
        ) as (bot, book):
            order_calls = []
            original = bot.exchange.create_order

            def watch(**kwargs):
                order_calls.append(kwargs.copy())
                return original(**kwargs)

            monkeypatch.setattr(bot.exchange, "create_order", watch)
            clock.move_to(bars.date.iloc[3].to_pydatetime())
            book.set_side("buy" if direction == "long" else "sell", resting=entry == "limit")
            show_signal(bot, pair, bars, 2, direction, "enter")
            assert bot.create_trade(pair)
            (trade,) = Trade.get_open_trades()
            first = finish_order(bot, book, trade, entry, phase="entry")
            assert trade.timeframe == timeframe_to_minutes(timeframe)
            assert trade.trade_direction == direction
            assert trade.contract_size == 1 and trade.leverage == 1
            assert trade.amount == 0.001 and trade.stake_amount == pytest.approx(60)
            assert first.safe_cost == pytest.approx(60)
            clock.move_to(bars.date.iloc[7].to_pydatetime())
            book.set_side(trade.exit_side, resting=exit_ == "limit")
            show_signal(bot, pair, bars, 6, direction, "exit")
            assert bot.handle_trade(trade)
            last = finish_order(bot, book, trade, exit_, phase="exit")
            assert trade.exit_reason == ExitType.EXIT_SIGNAL.value and not trade.is_open
            assert first.side == trade.entry_side and last.side == trade.exit_side
            assert len(order_calls) == 2
            assert [row["time_in_force"].upper() for row in order_calls] == ["GTC", "GTC"]
            assert [row["reduceOnly"] for row in order_calls] == [False, ":" in pair]
            assert [Decimal(str(row["amount"])) for row in order_calls] == [Decimal("0.001")] * 2
            assert last.safe_filled == first.safe_filled == 0.001
            assert not Trade.get_open_trades() and len(trade.orders) == 2
            bot.wallets.update()
            assert bot.wallets.get_owned(pair, pair.split("/")[0]) == 0
            wallet = bot.wallets.get_free(bot.config["stake_currency"])
            assert wallet == pytest.approx(1000, abs=1e-9)
            assert trade.close_profit_abs == pytest.approx(0, abs=1e-9)
            record_roundtrip(
                "bot",
                pair,
                direction,
                timeframe,
                entry,
                exit_,
                route="linear" if ":" in pair else "routed" if pair.endswith("/USDC") else "native",
                stake=60,
                leverage=trade.leverage,
                price=first.safe_price,
                step=trade.amount_precision,
                raw_multiplier=bot.exchange.markets[pair]["contractSize"],
                expected_quantity=0.001,
                filled_quantity=[first.safe_filled, last.safe_filled],
                leg_sides=[first.side, last.side],
                payload_quantity=None,
                candle_sha256=hashlib.sha256(bars.to_csv(index=False).encode()).hexdigest(),
                remaining_exposure=0.0,
                executed_entry=first.order_type,
                executed_exit=last.order_type,
                exit_reason=trade.exit_reason,
                wallet=wallet,
                pnl=trade.close_profit_abs,
            )


@pytest.mark.parametrize("short", [False, True], ids=["long", "short"])
def test_bot_partial_close_then_restart(default_conf_usdt, monkeypatch, short):
    with create_bot_case(
        default_conf_usdt, BTC_PERP, monkeypatch, entry="market", exit_="market", leverage=3
    ) as (bot, book):
        book.set_side("sell" if short else "buy")
        assert bot.execute_entry(BTC_PERP, 20, price=PRICE, is_short=short)
        (trade,) = Trade.get_open_trades()
        assert trade.amount == 0.001 and trade.leverage == 3 and trade.stake_amount == 20
        book.set_side(trade.exit_side)
        assert bot.execute_trade_exit(
            trade, PRICE, ExitCheckTuple(ExitType.PARTIAL_EXIT), sub_trade_amt=0.0004
        )
        assert trade.amount == 0.0006 and trade.stake_amount == 12
        tid = trade.id
        Trade.session.remove()
        trade = Trade.session.get(Trade, tid)
        assert trade.contract_size == 1 and trade.amount == 0.0006
        assert bot.execute_trade_exit(trade, PRICE, ExitCheckTuple(ExitType.EXIT_SIGNAL))
        assert not trade.is_open
        assert [o.safe_filled for o in trade.orders] == [0.001, 0.0004, 0.0006]


@pytest.mark.parametrize(("pair", "direction"), CONTEXTS)
@pytest.mark.parametrize("timeframe", INTERVALS)
def test_rpc_adjustments_and_partial_reductions(
    default_conf_usdt, monkeypatch, pair, direction, timeframe
):
    """Exercise force overrides, both adjustment signs and final close in the same actual bot."""
    from freqtrade.enums import SignalDirection
    from freqtrade.rpc import RPC

    bars = synthetic_bars(timeframe)
    with time_machine.travel(bars.date.iloc[3].to_pydatetime(), tick=False) as clock:
        with create_bot_case(
            default_conf_usdt,
            pair,
            monkeypatch,
            timeframe=timeframe,
            entry="market",
            exit_="market",
            config_update={"position_adjustment_enable": True},
        ) as (bot, book):
            rpc = RPC(bot)  # In process only: no RPC server, ports or exchange account.
            side = SignalDirection(direction)
            es = "buy" if direction == "long" else "sell"
            xs = "sell" if es == "buy" else "buy"
            bot.strategy.order_types.update(force_entry="limit", force_exit="limit")
            book.set_side(es, resting=True)
            trade = rpc._rpc_force_entry(pair, PRICE, order_side=side, stake_amount=60)
            assert (
                trade
                and trade.trade_direction == direction
                and trade.timeframe == timeframe_to_minutes(timeframe)
            )
            finish_order(bot, book, trade, "limit", phase="force-entry default")
            assert trade.amount == 0.001
            clock.move_to(bars.date.iloc[4].to_pydatetime())
            book.set_side(xs, resting=True)
            rpc._rpc_force_exit(str(trade.id), amount=0.0004, price=PRICE)
            finish_order(bot, book, trade, "limit", phase="partial force exit")
            assert trade.amount == 0.0006
            clock.move_to(bars.date.iloc[5].to_pydatetime())
            book.set_side(es)
            monkeypatch.setattr(bot.strategy, "adjust_trade_position", lambda **kw: 24)
            bot.check_and_call_adjust_trade_position(trade)
            assert trade.amount == 0.001 and trade.nr_of_successful_entries == 2
            clock.move_to(bars.date.iloc[6].to_pydatetime())
            book.set_side(xs)
            monkeypatch.setattr(bot.strategy, "adjust_trade_position", lambda **kw: -24)
            bot.check_and_call_adjust_trade_position(trade)
            assert trade.amount == 0.0006
            clock.move_to(bars.date.iloc[7].to_pydatetime())
            rpc._rpc_force_exit(str(trade.id), ordertype="market")
            assert not trade.is_open and trade.exit_reason == "force_exit"
            assert [o.safe_filled for o in trade.orders] == [0.001, 0.0004, 0.0004, 0.0004, 0.0006]
            assert [o.order_type for o in trade.orders] == [
                "limit",
                "limit",
                "market",
                "market",
                "market",
            ]
            record_bot_roles(
                bot,
                trade,
                timeframe,
                "force-adjust",
                [
                    "force_entry",
                    "force_partial_exit",
                    "adjust_entry",
                    "adjust_exit",
                    "force_exit_override",
                ],
                [0.001, 0.0004, 0.0004, 0.0004, 0.0006],
            )
            # Explicit entry override supersedes the configured force limit.
            book.set_side(es)
            second = rpc._rpc_force_entry(
                pair, PRICE, order_side=side, order_type="market", stake_amount=60
            )
            assert second and second.orders[0].order_type == "market" and second.amount == 0.001
            book.set_side(xs)
            rpc._rpc_force_exit(str(second.id), ordertype="market")
            assert not Trade.get_open_trades()
            record_bot_roles(
                bot,
                second,
                timeframe,
                "force-override",
                ["force_entry_override", "force_exit_override"],
                [0.001, 0.001],
            )


@pytest.mark.parametrize(("pair", "direction"), CONTEXTS)
@pytest.mark.parametrize("timeframe", INTERVALS)
def test_stop_and_emergency_roles(default_conf_usdt, monkeypatch, pair, direction, timeframe):
    from freqtrade.exceptions import InvalidOrderException

    bars = synthetic_bars(timeframe)
    with time_machine.travel(bars.date.iloc[3].to_pydatetime(), tick=False):
        with create_bot_case(
            default_conf_usdt,
            pair,
            monkeypatch,
            timeframe=timeframe,
            entry="market",
            exit_="market",
        ) as (bot, book):
            short = direction == "short"
            es = "sell" if short else "buy"
            xs = "buy" if short else "sell"

            def fresh_position():
                book.set_side(es)
                assert bot.execute_entry(pair, 60, price=PRICE, is_short=short)
                (t,) = Trade.get_open_trades()
                assert t.amount == 0.001 and t.timeframe == timeframe_to_minutes(timeframe)
                return t

            for kind in ("market", "limit"):
                bot.strategy.order_types.update(stoploss=kind, stoploss_on_exchange=False)
                trade = fresh_position()
                px = trade.stop_loss + (5 if short else -5)
                book.set_side(xs, price=px)
                assert bot.handle_trade(trade)
                assert not trade.is_open and trade.exit_reason == "stop_loss"
                assert trade.orders[-1].order_type == kind
                assert trade.orders[-1].safe_filled == 0.001

                record_bot_roles(
                    bot,
                    trade,
                    timeframe,
                    f"bot-stop-{kind}",
                    ["entry", "bot_stop"],
                    [0.001, 0.001],
                    attempted=kind,
                )
                bot.strategy.order_types.update(stoploss_on_exchange=True)
                trade = fresh_position()
                # Protection always uses only the remaining .0006 exposure.
                book.set_side(xs)
                assert bot.execute_trade_exit(
                    trade, PRICE, ExitCheckTuple(ExitType.PARTIAL_EXIT), sub_trade_amt=0.0004
                )
                assert trade.amount == 0.0006
                assert not bot.handle_stoploss_on_exchange(trade)
                if pair.endswith("/USDC") and kind == "market":
                    # Routed rejection is local. The bot may take its *ordinary* emergency exit.
                    assert not trade.is_open and trade.exit_reason == "emergency_exit"
                    assert not [o for o in trade.orders if o.ft_order_side == "stoploss"]
                else:
                    (stop,) = trade.open_sl_orders
                    assert stop.safe_amount == 0.0006 and stop.filled == 0
                    assert stop.stop_price == trade.stoploss_or_liquidation
                    book.set_side(xs, price=stop.stop_price + (5 if short else -5))
                    assert bot.handle_stoploss_on_exchange(trade)
                    assert not trade.is_open and trade.exit_reason == "stoploss_on_exchange"
                    assert trade.orders[-1].ft_order_side == "stoploss"
                assert trade.orders[-1].safe_filled == 0.0006
                assert not Trade.get_open_trades()
                record_bot_roles(
                    bot,
                    trade,
                    timeframe,
                    f"exchange-stop-{kind}",
                    ["entry", "partial_exit", trade.exit_reason],
                    [0.001, 0.0004, 0.0006],
                    attempted=kind,
                    outcome="route-refusal/emergency-close"
                    if trade.exit_reason == "emergency_exit"
                    else "stop-fill",
                )

            for emergency_type in (None, "limit", "market"):
                # Always exercise a failed placement, including on native/perpetual routes.
                bot.strategy.order_types.update(stoploss="limit", stoploss_on_exchange=True)
                if emergency_type is None:
                    bot.strategy.order_types.pop("emergency_exit", None)
                else:
                    bot.strategy.order_types["emergency_exit"] = emergency_type
                trade = fresh_position()
                book.set_side(xs)
                assert bot.execute_trade_exit(
                    trade, PRICE, ExitCheckTuple(ExitType.PARTIAL_EXIT), sub_trade_amt=0.0004
                )

                def rejected(*args, **kwargs):
                    raise InvalidOrderException("fabricated protective-order rejection")

                with monkeypatch.context() as mp:
                    mp.setattr(bot.exchange, "create_stoploss", rejected)
                    assert not bot.create_stoploss_order(trade, PRICE)
                assert not trade.is_open and trade.exit_reason == "emergency_exit"
                assert [o.safe_filled for o in trade.orders] == [0.001, 0.0004, 0.0006]
                assert trade.orders[-1].order_type == (emergency_type or "market")
                record_bot_roles(
                    bot,
                    trade,
                    timeframe,
                    f"emergency-{emergency_type or 'default'}",
                    ["entry", "partial_exit", "emergency_exit"],
                    [0.001, 0.0004, 0.0006],
                    attempted="limit",
                    outcome="injected-stop-refusal/emergency-close",
                )


@pytest.mark.parametrize("pair", ["BTC/USDT", BTC_PERP])
def test_rounds_non_grid_stake_down_in_real_bot(default_conf_usdt, monkeypatch, pair):
    with time_machine.travel("2025-01-01T01:00:00Z", tick=False):
        with create_bot_case(
            default_conf_usdt, pair, monkeypatch, entry="market", exit_="market"
        ) as (bot, book):
            approved = Decimal("75.5496")
            assert approved / Decimal(PRICE) == Decimal("0.00125916")
            book.set_side("buy")
            assert bot.execute_entry(pair, float(approved), price=PRICE)
            (trade,) = Trade.get_open_trades()
            first = trade.orders[0]
            assert first.safe_filled == 0.0012 and trade.stake_amount == 72
            assert Decimal(str(first.safe_cost)) <= approved
            book.set_side("sell")
            assert bot.execute_trade_exit(trade, PRICE, ExitCheckTuple(ExitType.FORCE_EXIT))
            assert not trade.is_open and trade.orders[-1].safe_filled == 0.0012


@pytest.mark.parametrize("short", [False, True], ids=["long", "short"])
def test_restore_exchange_stop_without_premature_execution(default_conf_usdt, monkeypatch, short):
    with time_machine.travel("2025-01-01T01:00:00Z", tick=False):
        with create_bot_case(
            default_conf_usdt, BTC_PERP, monkeypatch, entry="market", exit_="market"
        ) as (bot, book):
            bot.strategy.order_types.update(stoploss="limit", stoploss_on_exchange=True)
            book.set_side("sell" if short else "buy")
            assert bot.execute_entry(BTC_PERP, 60, price=PRICE, is_short=short)
            (trade,) = Trade.get_open_trades()
            assert not bot.handle_stoploss_on_exchange(trade)
            (stop,) = trade.open_sl_orders
            trigger = stop.stop_price
            oid = stop.order_id
            tid = trade.id
            Trade.commit()
            Trade.session.remove()
            bot.exchange._dry_run_open_orders.clear()  # Clear restart-only memory.
            trade = Trade.session.get(Trade, tid)
            restored = bot.exchange.fetch_stoploss_order(oid, BTC_PERP)
            assert restored["side"] == trade.exit_side
            assert restored["triggerPrice"] == trigger and restored["status"] == "open"
            book.set_side(trade.exit_side, price=trigger + (5 if short else -5))
            assert bot.handle_stoploss_on_exchange(trade)
            assert not trade.is_open and trade.orders[-1].safe_filled == 0.001


@pytest.mark.parametrize("short", [False, True], ids=["long", "short"])
def test_funding_after_partial_restart_each_hour_only_once(default_conf_usdt, monkeypatch, short):
    sign = 1 if short else -1
    with time_machine.travel("2025-01-01T23:45:00Z", tick=False) as clock:
        with create_bot_case(
            default_conf_usdt,
            BTC_PERP,
            monkeypatch,
            timeframe="1h",
            entry="market",
            exit_="market",
            leverage=3,
            fee=0.001,
            funding_rate=0.0001,
        ) as (bot, book):
            book.set_side("sell" if short else "buy")
            assert bot.execute_entry(BTC_PERP, 20, price=PRICE, is_short=short)
            (trade,) = Trade.get_open_trades()
            assert trade.amount == 0.001 and trade.stake_amount == 20
            clock.move_to("2025-01-02T00:00:00Z")
            bot.update_funding_fees()
            assert trade.funding_fees == pytest.approx(sign * 0.006)
            book.set_side(trade.exit_side)
            assert bot.execute_trade_exit(
                trade, PRICE, ExitCheckTuple(ExitType.PARTIAL_EXIT), sub_trade_amt=0.0004
            )
            assert trade.amount == 0.0006 and trade.stake_amount == 12
            assert trade.orders[-1].funding_fee == pytest.approx(sign * 0.006)
            tid = trade.id
            Trade.session.remove()
            trade = Trade.session.get(Trade, tid)
            for _ in range(2):
                bot.update_funding_fees()
                assert trade.funding_fees == pytest.approx(sign * 0.006)
            clock.move_to("2025-01-02T01:00:00Z")
            assert bot.execute_trade_exit(trade, PRICE, ExitCheckTuple(ExitType.EXIT_SIGNAL))
            assert not trade.is_open and [o.safe_filled for o in trade.orders] == [
                0.001,
                0.0004,
                0.0006,
            ]
            # One full and one remaining exposure: 60000 * 0.0001 * (.001 + .0006).
            assert trade.funding_fees == pytest.approx(sign * 0.0096)
            assert trade.fee_open_currency == trade.fee_close_currency == "USDC"
            assert trade.close_profit_abs == pytest.approx(-0.12 + sign * 0.0096, abs=1e-8)
            bot.wallets.update()
            assert bot.wallets.get_free("USDC") == pytest.approx(
                1000 - 0.12 + sign * 0.0096, abs=1e-8
            )


@pytest.mark.parametrize("base_fee", [False, True], ids=["quote", "base"])
def test_bot_spot_exchange_fee_bounds_final_exit(default_conf_usdt, monkeypatch, base_fee):
    with time_machine.travel("2025-01-01T12:00:00Z", tick=False):
        with create_bot_case(
            default_conf_usdt, BTC_SPOT, monkeypatch, entry="market", exit_="market", step=1e-8
        ) as (bot, book):
            original = bot.exchange.create_order

            def entry_report(**kwargs):
                result = original(**kwargs)
                result["fee"] = {
                    "currency": "BTC" if base_fee else "USDT",
                    "cost": 0.000001 if base_fee else 0.06,
                    "rate": 0.001,
                }
                return result

            with monkeypatch.context() as local:
                local.setattr(bot.exchange, "create_order", entry_report)
                book.set_side("buy")
                assert bot.execute_entry(BTC_SPOT, 60, price=PRICE)
            (trade,) = Trade.get_open_trades()
            want = 0.000999 if base_fee else 0.001
            assert trade.orders[0].safe_filled == 0.001 and trade.amount == want
            assert trade.fee_open_currency == ("BTC" if base_fee else "USDT")
            bot.wallets.update()
            assert bot.wallets.get_owned(BTC_SPOT, "BTC") == want
            book.set_side("sell")
            assert bot.execute_trade_exit(trade, PRICE, ExitCheckTuple(ExitType.FORCE_EXIT))
            assert not trade.is_open and trade.orders[-1].safe_filled == want


@pytest.mark.parametrize(
    ("pair", "short"), [(BTC_SPOT, False), (BTC_PERP, False), (BTC_PERP, True)]
)
@pytest.mark.parametrize("rule", ["roi", "custom_exit", "trailing", "custom_stop", "liquidation"])
def test_exit_reasons_execute_selected_order_role(
    default_conf_usdt, monkeypatch, pair, short, rule
):
    # A spot cell must not be treated as a simulated liquidation.
    with time_machine.travel("2025-01-01T01:00:00Z", tick=False):
        with create_bot_case(
            default_conf_usdt,
            pair,
            monkeypatch,
            entry="market",
            exit_="market",
            leverage=3 if ":" in pair else 1,
            config_update={"stoploss": -0.99} if rule == "liquidation" else None,
        ) as (bot, book):
            bot.strategy.order_types["stoploss"] = "limit"
            book.set_side("sell" if short else "buy")
            assert bot.execute_entry(pair, 20 if ":" in pair else 60, price=PRICE, is_short=short)
            (trade,) = Trade.get_open_trades()
            if rule == "liquidation" and ":" not in pair:
                assert trade.liquidation_price is None
                return
            sign = -1 if short else 1
            market_price = PRICE
            reason = rule
            kind = "market"
            if rule == "roi":
                bot.strategy.minimal_roi = {0: 0.01}
                market_price = PRICE + sign * 2000
            elif rule == "custom_exit":
                monkeypatch.setattr(bot.strategy, "custom_exit", lambda **kwargs: "observed-custom")
                reason = "observed-custom"
            elif rule in ("trailing", "custom_stop"):
                if rule == "custom_stop":
                    monkeypatch.setattr(bot.strategy, "custom_stoploss", lambda **kwargs: -0.01)
                    bot.strategy.use_custom_stoploss = True
                else:
                    bot.strategy.trailing_stop = True
                    bot.strategy.trailing_stop_positive = 0.01
                book.set_side(trade.exit_side, price=PRICE + sign * 1000)
                assert not bot.handle_trade(trade)
                assert trade.is_stop_loss_trailing
                market_price = trade.stop_loss - sign * 10
                reason = "trailing_stop_loss"
                kind = "limit"
            else:
                # Use the actual adapter-based buffered liquidation level; do not set it by hand.
                bot.strategy.order_types["stoploss_on_exchange"] = True
                assert trade.liquidation_price and trade.liquidation_price > 0
                # The configured static stop is beyond the real, buffered liquidation line.
                assert (trade.stop_loss > trade.liquidation_price) is short
                market_price = trade.liquidation_price - sign * 10
                kind = "limit"
            book.set_side(trade.exit_side, price=market_price)
            assert bot.handle_trade(trade)
            order = trade.orders[-1]
            assert order.order_type == kind and order.side == trade.exit_side
            assert not trade.is_open and trade.exit_reason == reason and order.safe_filled == 0.001


@pytest.mark.parametrize(
    ("pair", "short"), [(BTC_SPOT, False), (BTC_PERP, False), (BTC_PERP, True)]
)
def test_partial_timeout_replace_race_and_recovery(default_conf_usdt, monkeypatch, pair, short):
    from freqtrade.exceptions import TemporaryError

    with time_machine.travel("2025-01-01T12:00:00Z", tick=False) as clock:
        with create_bot_case(
            default_conf_usdt,
            pair,
            monkeypatch,
            entry="limit",
            exit_="limit",
            config_update={"unfilledtimeout": {"entry": 1, "exit": 1, "unit": "minutes"}},
        ) as (bot, book):
            entry_side = "sell" if short else "buy"
            book.set_side(entry_side, resting=True)
            assert bot.execute_entry(pair, 60, price=PRICE, is_short=short)
            (trade,) = Trade.get_open_trades()
            first = trade.orders[0]
            oid = first.order_id
            snapshot = bot.exchange._dry_run_open_orders[oid]
            # Script partial exchange events, not the bot's amount or accounting.
            for filled in (0.0002, 0.0004):
                snapshot.update(
                    filled=filled,
                    remaining=float(Decimal("0.001") - Decimal(str(filled))),
                    cost=PRICE * filled,
                    average=PRICE,
                )
                assert not bot.update_trade_state(trade, oid)
                assert first.ft_is_open and first.safe_filled == filled
            clock.move_to("2025-01-01T12:02:00Z")
            with monkeypatch.context() as local:

                def lost_status(*args, **kwargs):
                    raise TemporaryError("fabricated temporary status failure")

                local.setattr(bot.exchange, "fetch_order", lost_status)
                bot.manage_open_orders()
            assert first.ft_is_open and len(trade.orders) == 1
            bot.manage_open_orders()
            assert first.status == "canceled" and first.safe_filled == 0.0004
            assert trade.amount == 0.0004 and trade.stake_amount == 24
            for _ in range(2):
                bot.update_trade_state(trade, oid)
                assert trade.amount == 0.0004
            book.set_side(trade.exit_side, resting=True)
            assert bot.execute_trade_exit(trade, PRICE, ExitCheckTuple(ExitType.EXIT_SIGNAL))
            prev = trade.orders[-1]
            raw = bot.exchange._dry_run_open_orders[prev.order_id]
            raw.update(filled=0.0001, remaining=0.0003, cost=6, average=PRICE)
            # Same quote price isolates size: only the unfilled .0003 may be replaced.
            bot.handle_replace_order(raw, prev, trade, PRICE, False, "replace", replacing=True)
            assert prev.status == "canceled" and len(trade.orders) == 3
            replacement = trade.orders[-1]
            assert replacement.safe_amount == 0.0003 and replacement.ft_is_open
            pending = dict(bot.exchange._dry_run_open_orders[replacement.order_id])
            # The market crosses between the last snapshot and the cancel.
            book.set_side(trade.exit_side)
            bot.handle_cancel_order(pending, replacement, trade, "timeout")
            assert not trade.is_open and replacement.status == "closed"
            assert [o.safe_filled for o in trade.orders] == [0.0004, 0.0001, 0.0003]
            assert not Trade.get_open_trades()


@pytest.mark.parametrize(
    ("entry_tif", "exit_tif"), [("ioc", "FOK"), ("fok", "IOC"), ("GTC", "gtc")]
)
@pytest.mark.parametrize(
    ("pair", "short"), [(BTC_SPOT, False), (BTC_PERP, False), (BTC_PERP, True)]
)
def test_tif_reaches_bot_submit_before_simulation(
    default_conf_usdt, monkeypatch, pair, short, entry_tif, exit_tif
):
    with time_machine.travel("2025-01-01T01:00:00Z", tick=False):
        with create_bot_case(
            default_conf_usdt,
            pair,
            monkeypatch,
            config_update={"order_time_in_force": {"entry": entry_tif, "exit": exit_tif}},
        ) as (bot, book):
            seen = []
            create = bot.exchange.create_order

            def submit(**kwargs):
                seen.append((kwargs["side"], kwargs["time_in_force"].upper()))
                return create(**kwargs)

            monkeypatch.setattr(bot.exchange, "create_order", submit)
            book.set_side("sell" if short else "buy")
            assert bot.execute_entry(pair, 60, price=PRICE, is_short=short)
            (trade,) = Trade.get_open_trades()
            book.set_side(trade.exit_side)
            assert bot.execute_trade_exit(trade, PRICE, ExitCheckTuple(ExitType.FORCE_EXIT))
            assert not trade.is_open and [o.safe_filled for o in trade.orders] == [0.001, 0.001]
            assert seen == [
                (trade.entry_side, entry_tif.upper()),
                (trade.exit_side, exit_tif.upper()),
            ]


@pytest.mark.parametrize("pair,short", [(BTC_SPOT, False), (BTC_PERP, False), (BTC_PERP, True)])
def test_replace_protection_funds_and_oversized_rpc(default_conf_usdt, monkeypatch, pair, short):
    from freqtrade.exceptions import InsufficientFundsError
    from freqtrade.rpc import RPC, RPCException

    with time_machine.travel("2025-01-01T01:00:00Z", tick=False) as clock:
        with create_bot_case(
            default_conf_usdt,
            pair,
            monkeypatch,
            entry="market",
            exit_="market",
            config_update={"trailing_stop": True},
        ) as (bot, book):
            book.set_side("sell" if short else "buy")
            assert bot.execute_entry(pair, 60, price=PRICE, is_short=short)
            (trade,) = Trade.get_open_trades()
            bot.strategy.order_types.update(
                stoploss="limit", stoploss_on_exchange=True, stoploss_on_exchange_interval=10
            )
            assert not bot.handle_stoploss_on_exchange(trade)
            (original,) = trade.open_sl_orders
            # Move the actual strategy's stop in the favorable direction.
            clock.move_to("2025-01-01T01:01:00Z")
            book.set_side(trade.exit_side, price=PRICE + (-1000 if short else 1000))
            assert not bot.handle_trade(trade)
            assert not bot.handle_stoploss_on_exchange(trade)
            (replacement,) = trade.open_sl_orders
            assert original.status == "canceled" and original.order_id != replacement.order_id
            assert (replacement.stop_price < original.stop_price) is short
            book.set_side(trade.exit_side)
            with monkeypatch.context() as local:

                def refusal(**kwargs):
                    raise InsufficientFundsError("fabricated insufficient account funds")

                local.setattr(bot.exchange, "create_order", refusal)
                assert not bot.execute_trade_exit(
                    trade, PRICE, ExitCheckTuple(ExitType.EXIT_SIGNAL)
                )
            assert trade.is_open and trade.amount == 0.001 and replacement.status == "canceled"
            assert bot.execute_trade_exit(
                trade, PRICE, ExitCheckTuple(ExitType.PARTIAL_EXIT), sub_trade_amt=0.0004
            )
            assert trade.amount == 0.0006 and not bot.handle_stoploss_on_exchange(trade)
            (resized,) = trade.open_sl_orders
            assert resized.safe_amount == 0.0006
            rpc = RPC(bot)
            with pytest.raises(RPCException, match="too small"):
                rpc._rpc_force_exit(str(trade.id), amount=0.00059)
            assert resized.ft_is_open
            # Deliberately request more than the remaining exposure. RPC must cap at full exit.
            rpc._rpc_force_exit(str(trade.id), ordertype="market", amount=1)
            assert not trade.is_open and resized.status == "canceled"
            assert trade.orders[-1].safe_filled == 0.0006 and not Trade.get_open_trades()


@pytest.mark.parametrize("status", ["expired", "rejected"])
def test_expired_or_rejected_entry_no_phantom_position(default_conf_usdt, monkeypatch, status):
    with time_machine.travel("2025-01-01T01:00:00Z", tick=False):
        with create_bot_case(default_conf_usdt, BTC_PERP, monkeypatch) as (bot, book):
            original = bot.exchange.create_order
            submitted = []

            def no_fill(**kwargs):
                submitted.append(kwargs.copy())
                order = original(**kwargs)
                assert order["status"] == "open" and order["filled"] == 0
                order.update(status=status, filled=0, remaining=order["amount"])
                return order

            monkeypatch.setattr(bot.exchange, "create_order", no_fill)
            book.set_side("buy", resting=True)
            assert not bot.execute_entry(BTC_PERP, 60, price=PRICE)
            assert len(submitted) == 1 and submitted[0]["amount"] == 0.001
            assert not Trade.get_open_trades()
            assert bot.wallets.get_free("USDC") == 1000


@pytest.mark.parametrize("pair,short", [(BTC_SPOT, False), (BTC_PERP, False), (BTC_PERP, True)])
def test_rpc_refuses_invalid_sizes_before_reconciling_or_cancelling(
    default_conf_usdt, monkeypatch, pair, short
):
    from unittest.mock import Mock

    from freqtrade.rpc import RPC, RPCException

    with time_machine.travel("2025-01-01T01:00:00Z", tick=False):
        with create_bot_case(
            default_conf_usdt, pair, monkeypatch, entry="market", exit_="limit"
        ) as (bot, book):
            book.set_side("sell" if short else "buy")
            assert bot.execute_entry(pair, 60, price=PRICE, is_short=short)
            (trade,) = Trade.get_open_trades()
            book.set_side(trade.exit_side, resting=True)
            assert bot.execute_trade_exit(trade, PRICE, ExitCheckTuple(ExitType.EXIT_SIGNAL))
            resting = trade.orders[-1]
            assert resting.ft_is_open and resting.safe_filled == 0
            rpc = RPC(bot)
            with monkeypatch.context() as mp:
                for name in ("create_order", "fetch_order", "cancel_order"):
                    spy = Mock(side_effect=AssertionError(f"invalid RPC should not reach {name}"))
                    mp.setattr(bot.exchange, name, spy)
                for invalid in (0.0, -0.0001, float("nan"), float("inf"), -float("inf")):
                    for target in (str(trade.id), "all"):
                        with pytest.raises(RPCException):
                            rpc._rpc_force_exit(target, ordertype="market", amount=invalid)
                        assert trade.is_open and trade.amount == 0.001
                        assert (
                            len(trade.orders) == 2
                            and resting.ft_is_open
                            and resting.safe_filled == 0
                        )
            # Once valid, cancel the old order and close only the requested amount.
            rpc._rpc_force_exit(str(trade.id), ordertype="market", amount=0.0004)
            assert not resting.ft_is_open and resting.status == "canceled"
            assert (
                trade.is_open and trade.amount == 0.0006 and trade.orders[-1].safe_filled == 0.0004
            )
            book.set_side(trade.exit_side)
            rpc._rpc_force_exit(str(trade.id), ordertype="market")
            assert not trade.is_open and trade.orders[-1].safe_filled == 0.0006
