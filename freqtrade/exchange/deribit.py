"""Simulation-only adapter for Deribit spot markets and linear perpetual swaps."""

import logging
from datetime import datetime
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from math import isfinite
from typing import Any, cast
from urllib.parse import urlsplit

import ccxt
from pandas import DataFrame, Timedelta, Timestamp

from freqtrade.constants import BuySell, ExchangeConfig
from freqtrade.data.converter import ohlcv_to_dataframe
from freqtrade.enums import CandleType, MarginMode, PriceType, RunMode, TradingMode
from freqtrade.exceptions import (
    ConfigurationError,
    DDosProtection,
    ExchangeError,
    InvalidOrderException,
    OperationalException,
    TemporaryError,
)
from freqtrade.exchange import Exchange
from freqtrade.exchange.common import retrier_async
from freqtrade.exchange.exchange_types import (
    CcxtBalances,
    CcxtOrder,
    CcxtPosition,
    FtHas,
    OHLCVResponse,
    OrderBook,
    Tickers,
)
from freqtrade.exchange.exchange_utils import ROUND_DOWN, ROUND_UP
from freqtrade.exchange.exchange_utils_timeframe import timeframe_to_msecs
from freqtrade.util.datetime_helpers import dt_ts


logger = logging.getLogger(__name__)


def _number(value: Any, name: str) -> Decimal:
    """Reject missing/invalid exchange metadata rather than permitting an unlimited order."""
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise InvalidOrderException(f"Invalid Deribit {name}: {value!r}") from None
    if not result.is_finite():
        raise InvalidOrderException(f"Invalid Deribit {name}: {value!r}")
    return result


def _uses_test_host(endpoint: Any) -> bool:
    if isinstance(endpoint, dict):
        return any(_uses_test_host(value) for value in endpoint.values())
    if not isinstance(endpoint, str):
        return False
    try:
        host = urlsplit(endpoint if "://" in endpoint else f"//{endpoint}").hostname
    except ValueError:
        return False
    return host is not None and host.rstrip(".").lower() == "test.deribit.com"


class Deribit(Exchange):
    """Use public data and simulated trading only, never a funded or testnet account."""

    _supported_trading_mode_margin_pairs = [
        (TradingMode.SPOT, MarginMode.NONE),
        (TradingMode.FUTURES, MarginMode.ISOLATED),
    ]
    _ft_has: FtHas = {
        "stoploss_on_exchange": True,
        "stoploss_order_types": {"limit": "limit", "market": "market"},
        "stop_price_prop": "triggerPrice",
        "order_time_in_force": ["GTC", "IOC", "FOK"],
        "ohlcv_candle_limit": 1000,
        "bounded_ohlcv_history": True,
        "trades_has_history": True,
        "tickers_have_percentage": False,
        "tickers_have_quoteVolume": False,
        "ws_enabled": {"ohlcv": False, "orderbook": False},
    }

    _ft_has_futures: FtHas = {
        "stop_price_type_field": "trigger",
        "uses_leverage_tiers": False,
        "funding_fee_timeframe": "1h",
        "funding_fee_candle_limit": 720,
        "mark_ohlcv_timeframe": "1h",
        "mark_ohlcv_price": "futures",
        "balance_includes_unrealized_pnl": True,
        "stop_price_type_value_mapping": {
            PriceType.LAST: "last_price",
            PriceType.MARK: "mark_price",
            PriceType.INDEX: "index_price",
        },
    }

    def build_ft_has(self, exchange_conf: ExchangeConfig) -> None:
        # This startup hook runs before either CCXT client is constructed, even
        # when the caller disables post-market-load exchange validation.
        if self._config.get("runmode") == RunMode.LIVE or self._config.get("dry_run") is not True:
            raise ConfigurationError("Deribit is simulation-only and requires dry_run: true.")
        if exchange_conf.get("demo_trading"):
            raise ConfigurationError("Deribit testnet and demo trading are not supported.")
        # CCXT can select its testnet from either constructor kwargs or nested
        # options, independently for the sync and async clients.
        for section in ("exchange", "ccxt_config", "ccxt_sync_config", "ccxt_async_config"):
            settings = exchange_conf if section == "exchange" else exchange_conf.get(section)
            if not isinstance(settings, dict):
                continue
            for values in (settings, settings.get("options")):
                if not isinstance(values, dict):
                    continue
                urls = values.get("urls")
                api = urls.get("api") if isinstance(urls, dict) else None
                if (
                    any(values.get(k) for k in ("sandbox", "testnet"))
                    or _uses_test_host(values.get("hostname"))
                    or _uses_test_host(api)
                ):
                    raise ConfigurationError(
                        f"Deribit testnet and sandbox are not supported ({section})."
                    )
        super().build_ft_has(exchange_conf)

    def market_is_future(self, market: dict[str, Any]) -> bool:
        info = market.get("info") or {}
        return (
            super().market_is_future(market)
            and market.get("quote") in ("USDC", "USDT")
            and market.get("quote") == market.get("settle")
            and market.get("inverse") is not True
            and not (market.get("option") or market.get("future"))
            and info.get("kind") == "future"
            and info.get("settlement_period") == "perpetual"
        )

    def market_is_tradable(self, market: dict[str, Any]) -> bool:
        return (
            market.get("active") is True
            and market.get("quote") in ("USDC", "USDT")
            and super().market_is_tradable(market)
        )

    def validate_stakecurrency(self, stake_currency: str) -> None:
        if not self._markets:
            return super().validate_stakecurrency(stake_currency)
        quotes = sorted({m["quote"] for m in self._markets.values() if self.market_is_tradable(m)})
        if stake_currency not in quotes:
            raise ConfigurationError(
                f"No active Deribit {self.trading_mode} market uses {stake_currency} as quote. "
                f"Available currencies: {', '.join(quotes) or 'none'}."
            )

    def infer_historical_price_tick(self) -> bool:
        # A flat or sparse Deribit sample can contain only coarser prices than
        # the real grid. It must not widen the stop or limit tick in backtests.
        return False

    def get_contract_size(self, pair: str) -> float | None:
        # The contract specification is real (and remains in the CCXT market), but
        # neither the linear order API nor the corresponding response accepts a
        # count of contracts. Freqtrade's base -> API-unit conversion is identity.
        if self.trading_mode == TradingMode.SPOT:
            return 1.0
        market = self.markets.get(pair)
        return 1.0 if market and self.market_is_future(market) else None

    def _checked_amount(self, pair: str, amount: float, rate: float) -> float:
        market = self.markets.get(pair)
        if not market or not self.market_is_tradable(market):
            raise InvalidOrderException(f"Unsupported Deribit market: {pair}.")
        if self._config.get("stake_currency") != market["quote"]:
            raise InvalidOrderException(f"Stake currency does not match the market: {pair}.")
        qty = _number(amount, "amount")
        price = _number(rate, "price")
        step = _number(self.get_precision_amount(pair), "quantity increment")
        if min(qty, price, step) <= 0:
            raise InvalidOrderException("Deribit amount, price and increment must be positive.")
        # Use Freqtrade's same tick-size truncation as dry orders and backtesting.
        qty_out = _number(self.amount_to_precision(pair, float(qty)), "rounded amount")
        if not 0 < qty_out <= qty or qty_out % step:
            raise InvalidOrderException(f"Untradeable quantity {amount} for {pair}.")
        for field, value in (("amount", qty_out), ("cost", qty_out * price)):
            limits = (market.get("limits") or {}).get(field, {})
            for bound in ("min", "max"):
                raw_limit = limits.get(bound)
                if raw_limit is None:
                    continue
                limit = _number(raw_limit, f"{field} {bound}")
                if (
                    limit < 0
                    or (bound == "min" and value < limit)
                    or (bound == "max" and value > limit)
                ):
                    raise InvalidOrderException(
                        f"Deribit {pair} {field} {value} violates {bound} {limit}."
                    )
        return float(qty_out)

    def create_order(
        self,
        *,
        pair: str,
        ordertype: str,
        side: BuySell,
        amount: float,
        rate: float,
        leverage: float,
        time_in_force: str = "GTC",
        reduceOnly: bool = False,
        initial_order: bool = True,
    ) -> CcxtOrder:
        if ordertype not in ("market", "limit") or side not in ("buy", "sell"):
            raise InvalidOrderException(f"Unsupported Deribit order: {side} {ordertype}.")
        if time_in_force.upper() not in self._ft_has["order_time_in_force"]:
            raise InvalidOrderException(f"Unsupported Deribit time in force: {time_in_force}.")
        time_in_force = time_in_force.upper()
        # Validate cost against the same tick-aligned limit that will be submitted.
        reference = float(_number(rate, "price"))
        effective_price = (
            self.price_to_precision(pair, reference) if ordertype == "limit" else reference
        )
        amount = self._checked_amount(pair, amount, effective_price)
        if self.trading_mode == TradingMode.SPOT and (reduceOnly or leverage != 1):
            raise InvalidOrderException("Spot orders cannot use leverage or reduce-only.")
        return super().create_order(
            pair=pair,
            ordertype=ordertype,
            side=side,
            amount=amount,
            rate=rate,
            leverage=leverage,
            time_in_force=time_in_force,
            reduceOnly=reduceOnly,
            initial_order=initial_order,
        )

    def create_stoploss(
        self,
        pair: str,
        amount: float,
        stop_price: float,
        order_types: dict,
        side: BuySell,
        leverage: float,
    ) -> CcxtOrder:
        kind = order_types.get("stoploss", "market")
        ref = order_types.get("stoploss_price_type", PriceType.LAST)
        if kind not in ("market", "limit") or ref not in (
            PriceType.LAST,
            PriceType.MARK,
            PriceType.INDEX,
        ):
            raise InvalidOrderException(f"Unsupported Deribit protective order: {kind}, {ref}.")
        if self.trading_mode == TradingMode.SPOT:
            route = self._spot_route(self.markets.get(pair, {}))
            if route == "unknown" or (route == "routed" and kind == "market"):
                raise InvalidOrderException(
                    f"Deribit {route} spot route cannot place a {kind} stop."
                )
            if ref != PriceType.LAST or leverage != 1 or side != "sell":
                raise InvalidOrderException(
                    "Spot stops require a last-price sell of long inventory at 1x."
                )
        if side not in ("buy", "sell"):
            raise InvalidOrderException(f"Invalid Deribit stop side: {side}.")
        stop_price = float(_number(stop_price, "stop price"))
        rounding = ROUND_DOWN if side == "buy" else ROUND_UP
        price = self.price_to_precision(pair, stop_price, rounding_mode=rounding)
        if kind == "limit":
            ratio = _number(
                order_types.get("stoploss_on_exchange_limit_ratio", 0.99), "stop limit ratio"
            )
            if not 0 < ratio <= 1:
                raise InvalidOrderException("Deribit stop-limit ratio must be in (0, 1].")
            price = self.price_to_precision(
                pair,
                self._get_stop_limit_rate(stop_price, order_types, side),
                rounding_mode=rounding,
            )
        amount = self._checked_amount(pair, amount, price)
        order = super().create_stoploss(pair, amount, stop_price, order_types, side, leverage)
        # Persistence uses the stopPrice alias, regardless of CCXT's unified trigger field.
        if order.get("triggerPrice") is not None:
            order["stopPrice"] = order["triggerPrice"]
        return order

    def _order_contracts_to_amount(self, order: CcxtOrder) -> CcxtOrder:
        result = super()._order_contracts_to_amount(order)
        # CCXT 4.5.98 accepts only stop_price in its parser; the API also returns trigger_price.
        info = result.get("info") or {}
        trigger = result.get("triggerPrice")
        if trigger is None:
            trigger = info.get("trigger_price", info.get("stop_price"))
        if trigger is not None:
            result["stopPrice"] = result["triggerPrice"] = float(_number(trigger, "trigger price"))
        return result

    def stoploss_adjust(self, stop_loss: float, order: CcxtOrder, side: str) -> bool:
        if order.get("triggerPrice") is None:
            logger.warning(
                "Cannot reconcile Deribit stop %s without a trigger; not replacing.",
                order.get("id"),
            )
            return False
        return super().stoploss_adjust(stop_loss, order, side)

    def fetch_positions(
        self, pair: str | None = None, params: dict | None = None
    ) -> list[CcxtPosition]:
        """Use the reported base exposure, not CCXT's contracts (raw Deribit size)."""
        positions = super().fetch_positions(pair, params)
        result: list[CcxtPosition] = []
        for position in positions:
            symbol = position.get("symbol")
            market = self.markets.get(symbol)
            if not market or not self.market_is_future(market):
                continue
            info = cast(dict[str, Any], position).get("info") or {}
            try:
                base = _number(info.get("size_currency"), "position size_currency")
                # Raw size is NOT necessarily in coins. Never use it as a fallback.
                raw_size = _number(info.get("size"), "position size")
                if bool(raw_size) != bool(base):
                    raise InvalidOrderException("contradictory zero position sizes")
                if not base:
                    continue
                direction = info.get("direction")
                side = {"buy": "long", "sell": "short"}.get(direction)
                if (
                    not side
                    or side != position.get("side")
                    or (side == "long" and (base < 0 or raw_size < 0))
                    or (base < 0 and raw_size > 0)
                    or (base > 0 and raw_size < 0)
                ):
                    raise InvalidOrderException("contradictory position direction")
                result.append({**position, "contracts": float(abs(base))})
            except InvalidOrderException as exc:
                logger.warning("Ignoring ambiguous Deribit position for %s: %s", symbol, exc)
        return result

    @staticmethod
    def _spot_route(market: dict) -> str:
        """Deribit omits BOTH flags on the native book (August 2026 API change)."""
        info = market.get("info") or {}
        if info.get("kind") != "spot" or not info.get("instrument_name"):
            return "unknown"
        flags = [info[k] for k in ("is_csr", "is_cbe_routed") if k in info]
        if not flags:
            return "native"
        if any(type(flag) is not bool for flag in flags) or len(set(flags)) != 1:
            return "unknown"
        return "routed" if flags[0] else "native"

    def market_is_spot(self, market: dict[str, Any]) -> bool:
        return (
            super().market_is_spot(market)
            and market.get("type") == "spot"
            and not (
                market.get("contract")
                or market.get("swap")
                or market.get("future")
                or market.get("option")
            )
            and (market.get("info") or {}).get("kind") == "spot"
        )

    def validate_trading_mode_and_margin_mode(
        self,
        trading_mode: TradingMode,
        margin_mode: MarginMode | None,
        allow_none_margin_mode: bool = False,
    ) -> None:
        if trading_mode == TradingMode.SPOT and margin_mode not in (None, MarginMode.NONE):
            raise ConfigurationError("Deribit spot margin is not supported.")
        super().validate_trading_mode_and_margin_mode(
            trading_mode, margin_mode, allow_none_margin_mode
        )

    def _lev_prep(self, pair: str, leverage: float, side: BuySell, accept_fail: bool = False):
        # "isolated" is a simulator assumption, not an exchange margin-mode setting.
        return

    def get_max_leverage(self, pair: str, stake_amount: float | None) -> float:
        if self.trading_mode != TradingMode.FUTURES:
            return 1.0
        market = self._markets.get(pair, {})
        caps = []
        for raw in (
            (market.get("info") or {}).get("max_leverage"),
            ((market.get("limits") or {}).get("leverage") or {}).get("max"),
        ):
            try:
                cap = float(raw)
            except (ValueError, TypeError, OverflowError):
                continue
            if isfinite(cap) and cap >= 1:
                caps.append(cap)
        return min(caps, default=1.0)

    def dry_run_liquidation_price(
        self,
        pair: str,
        open_rate: float,
        is_short: bool,
        amount: float,
        stake_amount: float,
        leverage: float,
        wallet_balance: float,
        open_trades: list,
    ) -> float | None:
        if self.trading_mode != TradingMode.FUTURES or self.margin_mode != MarginMode.ISOLATED:
            return None
        market = self._markets.get(pair, {})
        try:
            if not market or not self.market_is_future(market):
                return None
            price, quantity, collateral = (float(x) for x in (open_rate, amount, stake_amount))
            if not all(isfinite(x) and x > 0 for x in (price, quantity, collateral)):
                return None
            # Explicit fees, including zero, take precedence over instrument taker metadata.
            fee = self._config.get("fee")
            fee = float(market.get("taker") if fee is None else fee)
            if not isfinite(fee) or fee < 0:
                return None
            if self._leverage_tiers.get(pair):
                mmr, _ = self.get_maintenance_ratio_and_amt(pair, price * quantity)
            else:
                # Simulation approximation only; Deribit actual IM/MM varies by size.
                mmr = 0.5 / self.get_max_leverage(pair, stake_amount)
            r = mmr + fee
            if not isfinite(r) or not 0 <= r < 1:
                return None
            value = (
                (price + collateral / quantity) / (1 + r)
                if is_short
                else (price - collateral / quantity) / (1 - r)
            )
            # No representable positive liquidation level (not a buffered zero-dollar price).
            return value if isfinite(value) and value > 0 else None
        except (TypeError, ValueError, OverflowError):
            return None

    def calculate_funding_fees(
        self,
        df: DataFrame,
        amount: float,
        is_short: bool,
        open_date: datetime,
        close_date: datetime,
    ) -> float:
        # Each interest_1h describes the hour ending at its timestamp. On a fill at
        # the boundary, charge the old exposure for that hour, never its replacement.
        # The base implementation includes both endpoints; use (last_fill, now].
        return super().calculate_funding_fees(
            df, amount, is_short, Timestamp(open_date) + Timedelta(nanoseconds=1), close_date
        )

    async def _fetch_funding_rate_history(
        self,
        pair: str,
        timeframe: str,
        limit: int,
        since_ms: int | None = None,
        *,
        until_ms: int | None = None,
    ) -> list[list]:
        if timeframe != "1h" or limit < 1:
            raise OperationalException("Deribit realized funding history requires 1h observations.")
        hour = 3_600_000
        rows: dict[int, float] = {}
        end_ms = dt_ts() if until_ms is None else min(dt_ts(), until_ms)
        start = since_ms if since_ms is not None else (end_ms // hour - limit + 1) * hour
        for offset in range(0, limit, 720):
            page_start = start + offset * hour
            count = min(720, limit - offset)
            page_end = min(end_ms, page_start + count * hour - 1)
            if page_end < page_start:
                break
            # The timestamps already bound this request. A CCXT 'limit' slices
            # rows before deduplication and can discard the last valid observation.
            page = await self._api_async.fetch_funding_rate_history(
                pair, since=page_start, params={"until": page_end}
            )
            if not page:
                logger.warning(
                    "No hourly funding data for %s in %s..%s", pair, page_start, page_end
                )
            for record in page:
                timestamp = record.get("timestamp")
                raw = (record.get("info") or {}).get("interest_1h")
                if not isinstance(timestamp, int) or timestamp % hour:
                    raise OperationalException(
                        f"Invalid hourly funding timestamp for {pair}: {timestamp!r}"
                    )
                if timestamp < page_start or timestamp > page_end:
                    continue
                try:
                    rate = float(_number(raw, "hourly funding rate"))
                except InvalidOrderException as exc:
                    raise OperationalException(
                        f"Missing or invalid interest_1h for {pair} at {timestamp}."
                    ) from exc
                if not isfinite(rate) or (timestamp in rows and rows[timestamp] != rate):
                    raise OperationalException(
                        f"Inconsistent realized funding for {pair} at {timestamp}."
                    )
                rows[timestamp] = rate
        ordered = sorted(rows)
        expected_count = max(
            0, (min(end_ms, start + limit * hour - 1) // hour) - ((start + hour - 1) // hour) + 1
        )
        if len(rows) < expected_count:
            logger.warning(
                "Incomplete hourly funding coverage for %s: %s/%s observations.",
                pair,
                len(rows),
                expected_count,
            )
        # Freqtrade's current FUNDING_RATE storage schema is [timestamp, funding_rate].
        return [[ts, rows[ts]] for ts in ordered]

    def get_balances(self, params: dict | None = None) -> CcxtBalances:
        if self._config["dry_run"]:
            return {}
        return super().get_balances(params)

    def cancel_order(self, order_id: str, pair: str, params: dict | None = None) -> CcxtOrder:
        if not self._config["dry_run"]:
            return super().cancel_order(order_id, pair, params)
        try:
            order = self.fetch_dry_run_order(order_id)
        except InvalidOrderException:
            return {}
        if order.get("status") == "open":
            # A partial execution survives cancellation. Never resurrect a completed fill.
            order["status"] = "canceled"
            order["remaining"] = float(
                _number(order["amount"], "order amount")
                - _number(order.get("filled") or 0, "filled")
            )
        return order

    def check_dry_limit_order_filled(
        self, order: CcxtOrder, immediate: bool = False, orderbook: OrderBook | None = None
    ) -> CcxtOrder:
        if order.get("ft_order_type") == "stoploss":
            if order.get("side") == "stoploss":
                # The generic restore path uses ft_order_side (the order purpose),
                # not the actual buy/sell instruction saved in Order.side.
                from freqtrade.persistence import Order

                saved = Order.order_by_id(order["id"])
                if not saved or saved.side not in ("buy", "sell"):
                    raise InvalidOrderException(
                        "Cannot restore Deribit protective order direction."
                    )
                order["side"] = saved.side
            if order.get("triggerPrice") is None:
                logger.warning(
                    "Missing Deribit stop trigger on %s; cannot simulate fill.", order["id"]
                )
                return order
            order["stopPrice"] = order["triggerPrice"]
        if order.get("status") != "open":
            return order
        return super().check_dry_limit_order_filled(order, immediate, orderbook)

    def _require_public_history(self, pair: str) -> None:
        m = self.markets.get(pair)
        if not m or not self.market_is_tradable(m):
            raise OperationalException(f"Unsupported Deribit historical market {pair}.")
        if self.market_is_spot(m) and self._spot_route(m) != "native":
            raise OperationalException(
                f"No native Deribit candles or trade history for routed/unknown spot {pair}. "
                "Use separately sourced local data for offline replay."
            )

    def _require_candle_history(self, pair: str, timeframe: str, candle_type: CandleType) -> None:
        self._require_public_history(pair)
        if timeframe not in self.timeframes:
            raise OperationalException(f"Not a native Deribit timeframe: {timeframe}")
        allowed = (
            {CandleType.FUTURES, CandleType.FUNDING_RATE}
            if self.trading_mode == TradingMode.FUTURES
            else {CandleType.SPOT}
        )
        if candle_type not in allowed:
            raise OperationalException(f"Unsupported Deribit candle type: {candle_type}")

    async def _async_get_candle_history(
        self, pair: str, timeframe: str, candle_type: CandleType, since_ms: int | None = None
    ) -> OHLCVResponse:
        self._require_candle_history(pair, timeframe, candle_type)
        response = await super()._async_get_candle_history(pair, timeframe, candle_type, since_ms)
        rows = response[3]
        if rows and candle_type != CandleType.FUNDING_RATE:
            step = timeframe_to_msecs(timeframe)
            # A later page/refresh must agree with both this batch and the cache.
            anchor = self._pairs_last_refresh_time.get((pair, timeframe, candle_type), rows[0][0])
            if any(r[0] % 60_000 or (r[0] - anchor) % step for r in rows):
                raise OperationalException(f"Inconsistent native Deribit candle phase for {pair}.")
        return response

    @retrier_async
    async def _fetch_bounded_history_page(
        self, pair: str, timeframe: str, candle_type: CandleType, start: int, end: int, limit: int
    ) -> list[list]:
        try:
            if candle_type == CandleType.FUNDING_RATE:
                return await self._fetch_funding_rate_history(
                    pair, timeframe, limit, start, until_ms=end
                )
            # CCXT maps 'until' to the venue's end_timestamp. Its default limit
            # would calculate the end from a 1,000-bar window, not the timerange.
            return await self._api_async.fetch_ohlcv(
                pair, timeframe=timeframe, since=start, params={"until": end}
            )
        except ccxt.NotSupported as exc:
            raise OperationalException(f"Deribit does not provide {candle_type} history.") from exc
        except ccxt.DDoSProtection as exc:
            raise DDosProtection(exc) from exc
        except (ccxt.OperationFailed, ccxt.ExchangeError) as exc:
            raise TemporaryError(f"Cannot download Deribit history for {pair}: {exc}") from exc
        except ccxt.BaseError as exc:
            raise OperationalException(
                f"Cannot download Deribit history for {pair}: {exc}"
            ) from exc

    async def _async_get_historic_ohlcv(
        self,
        pair: str,
        timeframe: str,
        since_ms: int,
        candle_type: CandleType,
        raise_: bool = False,
        until_ms: int | None = None,
    ) -> OHLCVResponse:
        if until_ms is None:
            return await super()._async_get_historic_ohlcv(
                pair, timeframe, since_ms, candle_type, raise_=raise_
            )
        self._require_candle_history(pair, timeframe, candle_type)
        limit = self.ohlcv_candle_limit(timeframe, candle_type, since_ms)
        width = timeframe_to_msecs(timeframe) * limit
        rows = []
        # Use explicit bounded pages even at the tail. Never use the server's
        # current dates or a latest-candle fast path to fill a historical range.
        for start in range(since_ms, until_ms, width):
            try:
                rows.extend(
                    await self._fetch_bounded_history_page(
                        pair, timeframe, candle_type, start, min(until_ms, start + width) - 1, limit
                    )
                )
            except (TemporaryError, OperationalException):
                if raise_:
                    raise
                logger.exception("Unable to fetch bounded Deribit history page for %s.", pair)
        return (
            pair,
            timeframe,
            candle_type,
            sorted(rows, key=lambda row: row[0]),
            self._drop_incomplete_candle(candle_type),
        )

    def _candle_is_final(
        self, last_candle_date: int, timeframe: str, curr_candle_date: int, fetch_start_ms: int
    ) -> bool:
        step = timeframe_to_msecs(timeframe)
        current = fetch_start_ms - (fetch_start_ms - last_candle_date) % step
        return last_candle_date < current and super()._candle_is_final(
            last_candle_date, timeframe, current, fetch_start_ms
        )

    def _now_is_time_to_refresh(self, pair: str, timeframe: str, candle_type: CandleType) -> bool:
        key = (pair, timeframe, candle_type)
        last = self._pairs_last_refresh_time.get(key)
        step = timeframe_to_msecs(timeframe)
        if last is None or last % step == 0:
            return super()._now_is_time_to_refresh(pair, timeframe, candle_type)
        now = dt_ts()
        current = now - (now - last) % step
        if last + step >= current:
            return False
        polled = self._pairs_last_poll_time.get(key, 0)
        return polled < current + self._ohlcv_candle_grace_ms(timeframe) or (
            now >= polled + self._ohlcv_max_poll_interval_ms
        )

    def get_historic_ohlcv(
        self,
        pair: str,
        timeframe: str,
        since_ms: int,
        candle_type: CandleType,
        is_new_pair: bool = False,
        until_ms: int | None = None,
    ) -> DataFrame:
        self._require_public_history(pair)
        end = min(until_ms, dt_ts()) if until_ms is not None else dt_ts()
        step = timeframe_to_msecs(timeframe)
        # Keep the final fully closed bar for historical ranges. An observation
        # of *realized* funding is already complete at the observation timestamp.
        with self._loop_lock:
            _, _, _, data, _ = self.loop.run_until_complete(
                self._async_get_historic_ohlcv(
                    pair, timeframe, since_ms, candle_type, raise_=True, until_ms=end
                )
            )
        observations: dict[int, list] = {}
        # Native chart candles need not start at an epoch multiple of the
        # resolution (e.g. a 3h chart at 02:00, 05:00, ... UTC). Preserve
        # the venue's actual phase. Realized funding is always on the hour.
        phase = 0 if candle_type == CandleType.FUNDING_RATE else None
        for row in data:
            if not row or not isinstance(row[0], int):
                raise OperationalException(f"Invalid Deribit {candle_type} timestamp for {pair}.")
            ts = row[0]
            if (
                ts < since_ms
                or ts >= end
                or (candle_type != CandleType.FUNDING_RATE and ts + step > end)
            ):
                continue
            if phase is None:
                phase = ts % step
            if (
                ts % 60_000
                or ts % step != phase
                or any(v is None or not isfinite(v) for v in row[1:])
                or (
                    candle_type != CandleType.FUNDING_RATE
                    and (
                        len(row) != 6
                        or row[3] <= 0
                        or row[5] < 0
                        or not row[3] <= min(row[1], row[4]) <= max(row[1], row[4]) <= row[2]
                    )
                )
            ):
                raise OperationalException(
                    f"Invalid Deribit {candle_type} observation for {pair} at {ts}."
                )
            if ts in observations and observations[ts] != row:
                raise OperationalException(f"Conflicting Deribit bars for {pair} at {ts}.")
            observations[ts] = row
        rows = [observations[t] for t in sorted(observations)]
        market = self.markets[pair]
        listed = market.get("created") or (market.get("info") or {}).get("creation_timestamp")
        lower_bound = max(since_ms, listed) if isinstance(listed, int) else since_ms
        offset = phase or 0
        first = ((lower_bound - offset + step - 1) // step) * step + offset
        latest = end - (1 if candle_type == CandleType.FUNDING_RATE else step)
        last = ((latest - offset) // step) * step + offset
        if first <= last and (
            not rows
            or rows[0][0] > first
            or rows[-1][0] < last
            or any(b[0] - a[0] != step for a, b in pairwise(rows))
        ):
            logger.warning(
                "Missing Deribit %s data for %s %s over %s..%s; gaps not filled.",
                candle_type,
                pair,
                timeframe,
                since_ms,
                end,
            )
        return ohlcv_to_dataframe(
            rows,
            timeframe,
            pair,
            fill_missing=False,
            drop_incomplete=False,
            candle_type=candle_type,
        )

    async def _async_fetch_trades(
        self, pair: str, since: int | None = None, params: dict | None = None
    ) -> tuple[list[list], Any]:
        self._require_public_history(pair)
        return await super()._async_fetch_trades(pair, since, params)

    async def _async_get_trade_history_time(
        self, pair: str, until: int, since: int
    ) -> tuple[str, list[list]]:
        self._require_public_history(pair)
        # Deribit defaults to descending; explicitly ask for ASC and overlap
        # the last millisecond. Dedup by ID, never discard trades sharing a timestamp.
        limit = self._ft_has["trades_limit"]
        cursor = since
        result: dict[str, list] = {}
        while cursor <= until:
            batch, _ = await self._async_fetch_trades(
                pair, params={"start_timestamp": cursor, "end_timestamp": until, "sorting": "asc"}
            )
            if not batch:
                break
            last = max(r[0] for r in batch)
            for row in batch:
                if row[1] is None:
                    raise OperationalException(f"Missing Deribit trade ID for {pair}.")
                if since <= row[0] <= until:
                    result[row[1]] = row
            if len(batch) < limit or last > until:
                break
            if last <= cursor:
                raise OperationalException(
                    f"Deribit trade page saturated at {cursor} for {pair}; cannot prove coverage."
                )
            cursor = last
        return pair, sorted(result.values(), key=lambda r: (r[0], str(r[1])))

    def get_tickers(
        self,
        symbols: list[str] | None = None,
        *,
        cached: bool = False,
        market_type: TradingMode | None = None,
    ) -> Tickers:
        # CCXT Deribit rejects a batch without a currency or with mixed bases.
        # One summary request per quote and instrument kind covers the selected symbols.
        mode = market_type or self.trading_mode
        selected = {
            symbol: market
            for symbol, market in self.markets.items()
            if (symbols is None or symbol in symbols)
            and market.get("active") is True
            and (
                self.market_is_spot(market)
                if mode == TradingMode.SPOT
                else self.market_is_future(market)
            )
        }
        result: Tickers = {}
        kind = "spot" if mode == TradingMode.SPOT else "future"
        for quote in sorted({m["quote"] for m in selected.values()}):
            key = f"deribit_tickers_{kind}_{quote}"
            with self._cache_lock:
                batch = self._fetch_tickers_cache.get(key) if cached else None
            if batch is None:
                try:
                    batch = self._api.fetch_tickers(None, {"code": quote, "kind": kind})
                except ccxt.BaseError as exc:
                    raise ExchangeError(
                        f"Cannot fetch Deribit {quote} {kind} tickers: {exc}"
                    ) from exc
                with self._cache_lock:
                    self._fetch_tickers_cache[key] = batch
            result.update({s: t for s, t in batch.items() if s in selected})
        return result
