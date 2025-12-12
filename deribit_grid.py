"""
For Deribit, MM = mm_factor * Position IM
Position IM = Worst Case Scenario + Basis/Roll Shock + Delta Shock + Decoupling Shock
ref: https://static.deribit.com/files/CrossPortfolioMarginGuide.pdf

1. Worst Case Scenario is calculated on the whole portfolio (usd_worst_pnl)
    - The worst-case-scenario out of the Risk Matrix and the Extended Table.
    - The Risk Matrix is 9 spot shocks (named Bucket -4 to +4) * 3 vol shocks
    - Extended Table is 8 extreme spot shocks (-66% to +500%) with vol shock up.
    - The pnl for the Extended Table is adjusted by a `margin_multiplier` and dampened by a `dampener`.
2. Basis/Roll Shock is calculated per base currency (e.g. BTC, ETH, USDC) and summed up
    - `annualised_move_risk` and `min_expiry_delta_shock` are obtained from Deribit API.
    - For perps, years_to_expiry = 0
    - Net Notional Delta (in USD) = the sum of
      [delta of the option (in USD) - mark_px of the option (in USD)]
      across all futures and options for one expiry
    - Minimum Roll Shock = the sum of
      [abs(Net Notional Delta (in USD)) * min_expiry_delta_shock]
      across all expiries
    - Annualised Roll Shock = the sum of
      [max(e^(annualised_move_risk * years_to_expiry)-1, min_expiry_delta_shock) * Net Notional Delta (in USD)]
      across all expiries
    - For each base currency, Roll Shock = max(Minimum Roll Shock, abs(Annualised Roll Shock))
    - Final Roll Shock = the sum of Roll Shock across all base currencies
3. Delta Shock is calculated per currency pair (e.g. BTC_USD, SOL_USDC) and summed up
    - Divide the position into two buckets: (1) long options and (2) short options + futures
    - Net Delta of (1) are only included if they offset the Net Delta of (2))
    - if fut_and_short_options_delta < 0:
      delta_for_shock = abs(min(max(net_delta_1 + net_delta_2, net_delta_2), 0))
      if fut_and_short_options_delta >= 0:
      delta_for_shock = abs(max(min(net_delta_1 + net_delta_2, net_delta_2), 0))
    - `delta_total_liquid_shock_threshold`, `increment`, and `max_delta_shock` are obtained from Deribit API
    - stable_index = 1 if settlement_ccy is BTC or ETH; USDC_USD_index if settlement_ccy is USDC
    - Delta Shock (in USD) = the sum of
            [
                min(
                    max(delta_for_shock * index - delta_total_liquid_shock_threshold, 0) * delta_for_shock * increment,
                    max_delta_shock * index * delta_for_shock
                )
            ] * stable_index
        across all currency pairs
4. Decoupling Shock
    - Matrix Output Margin = Sum of the worst case scenario of each base currency (ccy_worst_pnl)
    - Decoupling Shock = Matrix Output Margin - Worst Case Scenario

The position IM and MM is calculated for the whole portfolio.

The settings are defined in MongoDB under {name:"deribit", kind:"MARGINS_GRID"}
    - settings contain ccys lists, orbit's scenarios and alert thresholds.
    - "ccys" contains a dictionary of base currency to the currency pairs: {base_ccy: [[dom_ccy, for_ccy]]},

Orbit implements our own spot and vol shocks. For each scenario, compute the equity and MM.
    - Equity includes unrealised PNL from positions.
    - When calculating equity, need to apply a 20% haircut to XRP cash and 100% haircut to SOL cash.
    - When calculating MM, need to apply a further 10% reduction for quoting PAXG options.

This script can also produce a "T+n" report which assumes that options expiring in n hours settle at current spot.
    - Deribit settles in base currency (BTC/ETH for BTC/ETH, USDC for SOL/MATIC/XRP)

The script verifies the equity and MM for the (0,0) scenario against values retrieved from Deribit's API
"""

import argparse
import datetime
import logging
from functools import lru_cache
from typing import Any

import numpy
import pandas

# Configure module logger
logger = logging.getLogger(__name__)

# Cache TTL for PME params (in seconds) - params don't change frequently
_PME_PARAMS_CACHE_TTL = 300  # 5 minutes

from job.margins_alert.exchange_grid_util import (
    MarginResult,
    MarginResults,
    Scenario,
    expected_portfolio,
    get_pricing_params,
    trades_by_ccy,
    trades_by_product,
    prepare_message,
    price_vol_fwd,
)
from quant.black_scholes import bs_delta, bs_price
from quant.date_util import year_fraction
from quant.market_data import MarketData
from quant.model import MonteCarlo, NSim
from quant.mongodb import MongoDB
from quant.portfolio import Portfolio
from quant.product import Cash, CashFlow, Future, Product, VanillaOption, Perpetual
from quant.server import Deribit
from quant.vol_model.vol_surface import VolParamSurface
from util.log_and_alert import notify_slack


class DeribitSingleScenario:
    def __init__(
        self,
        spot_shocks: list[float],
        vol_up: float,
        vol_down: float,
        min_vol_up: float,
    ):
        self.spot_shocks = spot_shocks
        self.vol_up = vol_up
        self.vol_down = vol_down
        self.min_vol_up = min_vol_up

    def get_all_mds_volshocks(self, ccy: str, md: MarketData):
        def shock_vol_flat(vol, vol_mod):
            return vol

        def shock_vol_up(vol, vol_mod):
            return max(vol * (1 + (self.vol_up * vol_mod)), self.min_vol_up)

        def shock_vol_down(vol, vol_mod):
            return max(vol * max((1 - (self.vol_down * vol_mod)), 0.0001), 0)

        vol_shock_fns = (shock_vol_down, shock_vol_flat, shock_vol_up)
        for spot_shock in self.spot_shocks:
            shocked_md = md.get_shocked_md(shock=spot_shock, ccys=[ccy])
            yield shocked_md, vol_shock_fns


def _get_spot_shocks(ccy_pair: str, pme_params: dict[str, Any]) -> list[float]:
    price_range = pme_params["ccy_pair_info"][ccy_pair]["price_range"]
    buckets_count = pme_params["buckets_count"]
    # round shocks to 1bps
    return [round(r, 4) for r in numpy.linspace(-price_range, price_range, buckets_count * 2 + 1)]


def _calculate_risk_matrix(
    ccy_pairs: list[str],
    ccy_trades: dict[str, list[Product]],
    vols: dict[str, VolParamSurface],
    pme_params: dict[str, Any],
    pnl_column_names: list[str],
    valuate_date: datetime.datetime,
    model: MonteCarlo,
    n_sim: NSim,
    md: MarketData,
    pv_by_trade: dict[str, float],
) -> pandas.DataFrame:
    all_results = []
    for ccy_pair in ccy_pairs:
        for_ccy, _ = ccy_pair.split("-")
        ccy_pair_info = pme_params["ccy_pair_info"][ccy_pair]
        vol = vols[for_ccy]  # all ccy pairs don't share the same for_ccy
        deribit_spot_shocks = _get_spot_shocks(ccy_pair, pme_params)
        for_ccy_trades = ccy_trades[for_ccy]
        for_ccy_product_trades = trades_by_product(for_ccy_trades)
        nonopts = (
            for_ccy_product_trades[Cash]
            + for_ccy_product_trades[CashFlow]
            + for_ccy_product_trades[Perpetual]
            + for_ccy_product_trades[Future]
        )
        opts = for_ccy_product_trades[VanillaOption]
        deribit_scenario = DeribitSingleScenario(
            spot_shocks=deribit_spot_shocks,
            vol_up=ccy_pair_info["vol_up"],
            vol_down=ccy_pair_info["vol_down"],
            min_vol_up=ccy_pair_info["min_vol_up"],
        )
        results = dict((trade.trade_info.as_key(), [trade.trade_info.as_key(), ccy_pair]) for trade in for_ccy_trades)
        for shocked_md, vol_shock_fns in deribit_scenario.get_all_mds_volshocks(ccy=for_ccy, md=md):
            # calculate pv of the nonopt_pf after spot shock
            _, scenario_trade_pv = Portfolio(nonopts).pv_mc(valuate_date, shocked_md, model, n_sim)
            for trade, pv, _ in scenario_trade_pv:
                trade_key = trade.trade_info.as_key()
                pnl = pv - pv_by_trade[trade_key]
                results[trade_key].extend([pnl] * len(vol_shock_fns))
            # calculate pv of the options for the vol scenarios
            for vanilla in opts:
                trade_key = vanilla.trade_info.as_key()
                fwd_old = md.get_fwd(dom_ccy=vanilla.dom_ccy, for_ccy=vanilla.for_ccy, date=vanilla.expiry)
                fwd_new = shocked_md.get_fwd(dom_ccy=vanilla.dom_ccy, for_ccy=vanilla.for_ccy, date=vanilla.expiry)

                t = year_fraction(valuate_date, vanilla.expiry)
                dte = t * 365
                vol_mod = (30 / dte) ** (ccy_pair_info["st_vega_power"] if dte < 30 else ccy_pair_info["lt_vega_power"])
                p = vol.get_param(vanilla.expiry)
                vol_flat = p.get_vol(fwd_old, vanilla.strike, t)
                for fn in vol_shock_fns:
                    shocked_vol = fn(vol_flat, vol_mod)
                    pv = vanilla.notional * bs_price(fwd_new, vanilla.strike, t, shocked_vol, 0, 0, vanilla.cp)
                    pnl = pv - pv_by_trade[trade_key]
                    results[trade_key].append(pnl)
        all_results.extend(results.values())
    pnl_by_trade = pandas.DataFrame(all_results, columns=["trade_key", "ccy_pair"] + pnl_column_names)
    return pnl_by_trade


def _calculate_extended_table(
    ccy_pairs: list[str],
    ccy_trades: dict[str, list[Product]],
    vols: dict[str, VolParamSurface],
    pme_params: dict[str, Any],
    pnl_column_names: list[str],
    valuate_date: datetime.datetime,
    model: MonteCarlo,
    n_sim: NSim,
    md: MarketData,
    pv_by_trade: dict[str, float],
) -> pandas.DataFrame:
    all_results = []
    for ccy_pair in ccy_pairs:
        for_ccy, _ = ccy_pair.split("-")
        ccy_pair_info = pme_params["ccy_pair_info"][ccy_pair]
        vol = vols[for_ccy]
        for_ccy_trades = ccy_trades[for_ccy]
        for_ccy_product_trades = trades_by_product(for_ccy_trades)
        nonopts = (
            for_ccy_product_trades[Cash]
            + for_ccy_product_trades[CashFlow]
            + for_ccy_product_trades[Perpetual]
            + for_ccy_product_trades[Future]
        )
        opts = for_ccy_product_trades[VanillaOption]

        results = dict((trade.trade_info.as_key(), [trade.trade_info.as_key(), ccy_pair]) for trade in for_ccy_trades)

        # only vol up is used for the extended table
        def shock_vol_up(vol, vol_mod):
            return max(vol * (1 + (ccy_pair_info["vol_up"] * vol_mod)), ccy_pair_info["min_vol_up"])

        for price_move in pme_params["price_moves"]:
            shocked_md = md.get_shocked_md(shock=price_move, ccys=[for_ccy])

            # calculate pv of the nonopt_pf after spot shock
            _, scenario_trade_pv = Portfolio(nonopts).pv_mc(valuate_date, shocked_md, model, n_sim)
            for t, pv, _ in scenario_trade_pv:
                trade_key = t.trade_info.as_key()
                pnl = pv - pv_by_trade[trade_key]
                results[trade_key].append(pnl)
            # calculate pv of the options for the vol scenarios
            for vanilla in opts:
                trade_key = vanilla.trade_info.as_key()
                fwd_old = md.get_fwd(dom_ccy=vanilla.dom_ccy, for_ccy=vanilla.for_ccy, date=vanilla.expiry)
                fwd_new = shocked_md.get_fwd(dom_ccy=vanilla.dom_ccy, for_ccy=vanilla.for_ccy, date=vanilla.expiry)
                t = year_fraction(valuate_date, vanilla.expiry)
                dte = t * 365
                vol_mod = (30 / dte) ** (ccy_pair_info["st_vega_power"] if dte < 30 else ccy_pair_info["lt_vega_power"])
                p = vol.get_param(vanilla.expiry)
                vol_flat = p.get_vol(fwd_old, vanilla.strike, t)
                shocked_vol = shock_vol_up(vol_flat, vol_mod)
                pv = vanilla.notional * bs_price(fwd_new, vanilla.strike, t, shocked_vol, 0, 0, vanilla.cp)
                pnl = pv - pv_by_trade[trade_key]
                results[trade_key].append(pnl)
        all_results.extend(results.values())
    pnl_by_trade = pandas.DataFrame(all_results, columns=["trade_key", "ccy_pair"] + pnl_column_names)
    return pnl_by_trade


def _calculate_delta_shock_margin(
    base_ccy: str,
    ccy_pair: str,
    ccy_trades: dict[str, list[Product]],
    vols: dict[str, VolParamSurface],
    pme_params: dict[str, Any],
    valuate_date: datetime.datetime,
    md: MarketData,
) -> float:
    for_ccy, dom_ccy = ccy_pair.split("-")
    spot = md.get_spot("USD", base_ccy)

    base_for_spot = md.get_spot(base_ccy, for_ccy)

    vol = vols[for_ccy]
    for_ccy_trades = ccy_trades[for_ccy]
    for_ccy_product_trades = trades_by_product(for_ccy_trades)
    futs = for_ccy_product_trades[Perpetual] + for_ccy_product_trades[Future]
    opts = for_ccy_product_trades[VanillaOption]

    long_options_delta = 0
    fut_and_short_options_delta = 0
    for trade in opts:
        fwd = md.get_fwd(dom_ccy=dom_ccy, for_ccy=for_ccy, date=trade.expiry)
        t = year_fraction(valuate_date, trade.expiry)
        p = vol.get_param(trade.expiry)
        v = p.get_vol(fwd, trade.strike, t)
        d = trade.notional * bs_delta(s=fwd, k=trade.strike, t=t, sigma=v, r_dom=0, r_for=0, cp=trade.cp)  # in for ccy
        if dom_ccy == "USDC":  # net delta = delta if USDC settlement
            net_d = d
        else:
            px = (price_vol_fwd(vanilla=trade, vol=vol, valuate_date=valuate_date, md=md) / spot) / base_for_spot
            net_d = d - px  # in for ccy
        if trade.notional > 0:
            long_options_delta += net_d
        else:
            fut_and_short_options_delta += net_d

    for trade in futs:
        fut_and_short_options_delta += trade.notional  # Deribit assumes delta for futures = notional

    total_delta = long_options_delta + fut_and_short_options_delta
    # delta from long options only considered if it offsets delta from futures and short options
    if fut_and_short_options_delta < 0:
        delta_for_shock = abs(min(max(total_delta, fut_and_short_options_delta), 0))
    else:
        delta_for_shock = abs(max(min(total_delta, fut_and_short_options_delta), 0))

    ccy_pair_info = pme_params["ccy_pair_info"][ccy_pair]
    delta_total_liquid_shock_threshold = ccy_pair_info["delta_total_liquid_shock_threshold"]
    max_delta_shock = ccy_pair_info["max_delta_shock"]
    increment = ccy_pair_info["increment"]

    stable_index = md.get_spot("USD", "USDC") if base_ccy == "USDC" else 1

    margin = (
        min(
            max(delta_for_shock * base_for_spot - delta_total_liquid_shock_threshold, 0) * delta_for_shock * increment,
            max_delta_shock * delta_for_shock * base_for_spot,
        )
        * stable_index
    )

    return margin


def _calculate_basis_shock_margin(
    base_ccy: str,
    ccy_pairs: list[str],
    ccy_trades: dict[str, list[Product]],
    vols: dict[str, VolParamSurface],
    valuate_date: datetime.datetime,
    md: MarketData,
    pme_params: dict[str, Any],
) -> float:
    ccy_info = pme_params["ccy_info"][base_ccy]
    min_expiry_delta_shock = ccy_info["min_expiry_delta_shock"]
    annualised_move_risk = ccy_info["annualised_move_risk"]

    basis_shock_margin = 0
    for ccy_pair in ccy_pairs:
        for_ccy, _ = ccy_pair.split("-")
        for_spot = md.get_spot("USD", for_ccy)
        vol = vols[for_ccy]

        for_ccy_trades = ccy_trades[for_ccy]
        for_ccy_product_trades = trades_by_product(for_ccy_trades)
        trades = (
            for_ccy_product_trades[Perpetual] + for_ccy_product_trades[Future] + for_ccy_product_trades[VanillaOption]
        )
        pfs_by_expiry = Portfolio(trades).by_expiry(keep_no_expiry=True)

        minimum_roll_shock = 0
        annualised_roll_shock = 0
        deltas = {}
        for expiry, pf in pfs_by_expiry.items():
            delta = 0
            if expiry == "no_expiry":
                expiry = valuate_date  # perps have yte 0

            for trade in pf.trades:
                if isinstance(trade, VanillaOption):
                    fwd = md.get_fwd(dom_ccy=trade.dom_ccy, for_ccy=trade.for_ccy, date=trade.expiry)
                    t = year_fraction(valuate_date, trade.expiry)
                    p = vol.get_param(trade.expiry)
                    v = p.get_vol(fwd, trade.strike, t)
                    d = (
                        for_spot
                        * trade.notional
                        * bs_delta(s=fwd, k=trade.strike, t=t, sigma=v, r_dom=0, r_for=0, cp=trade.cp)
                    )  # in USD
                    mark_px = trade.notional * bs_price(
                        s=fwd, k=trade.strike, t=t, sigma=v, r_dom=0, r_for=0, cp=trade.cp
                    )  # in USD
                    net_d = d - mark_px
                elif isinstance(trade, (Future, Perpetual)):
                    net_d = 1 * trade.notional * md.get_spot("USD", base_ccy)
                else:  # skip CashFlow and Cash
                    continue
                delta += net_d  # in USD
            deltas[expiry] = delta
            minimum_roll_shock += abs(delta) * min_expiry_delta_shock
            t = year_fraction(valuate_date, expiry)
            annualised_roll_shock += (
                max(
                    numpy.exp(t * annualised_move_risk) - 1,
                    min_expiry_delta_shock,
                )
                * deltas[expiry]
            )
        basis_shock_margin += max(minimum_roll_shock, abs(annualised_roll_shock))  # in USD

    return basis_shock_margin


@lru_cache(maxsize=1)
def _fetch_pme_params_raw() -> dict[str, Any]:
    """
    Fetch raw PME parameters from Deribit API.
    Cached to avoid repeated API calls within a single run.
    Call clear_pme_cache() to invalidate if needed.
    """
    logger.debug("Fetching PME params from Deribit API...")
    deribit = Deribit()
    return deribit.request(method="public/pme/get_params", params={})


def clear_pme_cache() -> None:
    """Clear the PME parameters cache to force a fresh API call."""
    _fetch_pme_params_raw.cache_clear()
    logger.debug("PME params cache cleared")


def get_pme_params(ccys: dict[str, list[str]]) -> dict[str, Any]:
    """
    Get PME (Portfolio Margin Engine) parameters for the specified currencies.

    Args:
        ccys: Dictionary mapping base currency to list of currency pairs
              e.g., {"BTC": ["BTC-USD"], "ETH": ["ETH-USD"]}

    Returns:
        Dictionary containing:
        - ccy_info: Per-currency risk parameters
        - ccy_pair_info: Per-pair risk matrix parameters
        - buckets_count: Number of spot shock buckets
        - mm_factor: Maintenance margin factor (typically 0.8)
        - price_moves: Extended table price move scenarios
    """
    res = _fetch_pme_params_raw()

    ccy_info = {}
    ccy_pair_info = {}
    buckets_count = res["general"]["buckets_count"]  # used to calculate deribit_spot_shocks
    mm_factor = res["general"]["mm_factor"]  # used to convert IM to MM (should be 0.8x)

    for base_ccy, ccy_pairs in ccys.items():
        currency_info = res["currency"][base_ccy.lower()]
        ccy_info[base_ccy] = {
            "annualised_move_risk": currency_info["annualised_move_risk"],  # used to calculate basis shock
            "min_expiry_delta_shock": currency_info["min_annualised_move"],  # used to calculate basis shock
            "extended_dampener": currency_info["extended_dampener"],  # used to calculate extended table
        }

        for ccy_pair in ccy_pairs:
            for_ccy, dom_ccy = ccy_pair.split("-")
            risk_matrix_info = res["currency_pair"][f"{for_ccy.lower()}_{dom_ccy.lower()}"]
            ccy_pair_info[ccy_pair] = {
                "price_range": risk_matrix_info["price_range"],  # deribit_spot shocks
                "vol_up": risk_matrix_info["volatility_range_up"],  # deribit_vol_shocks
                "vol_down": risk_matrix_info["volatility_range_down"],  # deribit_vol_shocks
                "min_vol_up": risk_matrix_info["min_volatility_for_shock_up"],  # deribit_vol_shocks
                "st_vega_power": risk_matrix_info["short_term_vega_power"],  # deribit_vol_shocks
                "lt_vega_power": risk_matrix_info["long_term_vega_power"],  # deribit_vol_shocks
                "max_delta_shock": risk_matrix_info["max_delta_shock"],  # delta shock
                "delta_total_liquid_shock_threshold": risk_matrix_info[
                    "delta_total_liq_shock_threshold"
                ],  # delta shock
                "increment": risk_matrix_info["m_inc"],  # delta_shock
                "extended_table_factor": risk_matrix_info["extended_table_factor"],  # extended table
            }

    pme_params = {
        "ccy_info": ccy_info,
        "ccy_pair_info": ccy_pair_info,
        "buckets_count": buckets_count,
        "mm_factor": mm_factor,
        "price_moves": [-0.66, -0.33, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0],  # hardcoded, not available by API
    }
    return pme_params


def get_deribit_grid_texts(setting_name: str, time_bump: str | None, tolerance: float) -> tuple[str, str]:
    db = MongoDB()
    setting = db.get_setting(setting_name, kind="MARGINS_GRID")
    ccys = setting["ccys"]  # {base_ccy: [f'{for_ccy}-{dom_ccy}']}

    # USDC base_ccy should not have BTC or ETH as for_ccy
    for ccy_pair in ccys.get("USDC", []):
        for_ccy = ccy_pair.split("-")[0]
        assert for_ccy not in ["BTC", "ETH"], f"Invalid ccy_pair {ccy_pair} for base_ccy USDC"

    bespoke_spots_vols = [
        (spot, vol) for spot, vol in setting["spots_vols"] if abs(spot) <= setting["liquid_threshold_spot"]
    ]

    md_name = setting["md_name"]
    n_sim = NSim(setting["n_sim"])
    unique_ccys = list(
        set(ccys.keys()).union(c for v in ccys.values() for pair in v for c in pair.split("-") if c != "USD")
    )
    shocked_ccys = [c for c in unique_ccys if "USD" not in c]
    kalman_vol_kind = setting.get("kalman_vol_kind", {})
    today, base_md, model, n_sim, base_vol = get_pricing_params(
        ccys=unique_ccys, md_name=md_name, n_sim=n_sim, use_shifted=False, kalman_vol_kind=kalman_vol_kind
    )

    scenario = Scenario(
        spot_shocks=sorted(setting["spot_shocks"]),
        vol_shocks=sorted(setting["vol_shocks"]),
        bespoke_spot_vol_shocks=sorted(bespoke_spots_vols),
    )

    deribit = Deribit()
    portfolio = deribit.get_all_positions()
    exchange_results = _get_exchange_results()
    if time_bump is not None:
        portfolio = expected_portfolio(portfolio, valuate_date=today, md=base_md, time_bump=time_bump)

    product_trades = trades_by_product(portfolio.trades)
    ccy_trades = trades_by_ccy(portfolio.trades)

    results = []
    for spot_shock, vol_shock, md, vols in scenario.get_all_md_vols(
        ccys=shocked_ccys, base_md=base_md, base_vol=base_vol, with_base_vol=True
    ):
        # 1. Calculate Equity
        equity, pv_by_trade = calculate_equity(
            valuate_date=today,
            model=model,
            product_trades=product_trades,
            md=md,
            vols=vols,
        )

        # 2. Calculate Margin
        margin = (
            calculate_margin(
                ccys=ccys,
                n_sim=n_sim,
                valuate_date=today,
                model=model,
                ccy_trades=ccy_trades,
                md=md,
                vols=vols,
                pv_by_trade=pv_by_trade,
            )
            * setting["margin_discount"]
        )
        # margin reduced for quoting PAXG options

        result = MarginResult(spot_shock=spot_shock, vol_shock=vol_shock, equity=equity, margin=margin)
        results.append(result)
    margin_results = MarginResults(results)

    # 3. Format alerts and displays
    text, alert_msg = format_messages(
        margin_results=margin_results,
        exchange_results=exchange_results,
        time_bump=time_bump,
        tolerance=tolerance,
        ccys=ccys,
        scenario=scenario,
    )
    return text, alert_msg


def calculate_equity(
    valuate_date: datetime.datetime,
    model: MonteCarlo,
    product_trades: dict[type, list[Product]],
    md: MarketData,
    vols: dict[str, VolParamSurface],
) -> tuple[float, dict[str, float]]:
    """
    Also returns the PV of each trade, to calculate the PNL of each trade individually later
    """
    pv_by_trade = {}  # {key: pv}

    # do pv_mc per nonopt trade to implement haircuts
    nonopt_pv = 0.0
    for t in product_trades[Cash] + product_trades[CashFlow] + product_trades[Perpetual] + product_trades[Future]:
        pv = t.pv_mc(valuate_date, md, model)
        # Assume all XRP cash is implied to USDC at 20% of the haircut
        if isinstance(t, Cash) and t.ccy == "XRP":
            pv *= 0.8  # hardcoded, no endpoint available
        if isinstance(t, Cash) and t.ccy == "SOL":
            pv *= 0
        # StETH issuer risk: 15% haircut (only 85% of value recognized)
        if isinstance(t, Cash) and t.ccy in ("STETH", "stETH"):
            pv *= 0.85  # hardcoded, consistent with XRP/SOL handling
        pv_by_trade[t.trade_info.as_key()] = pv
        nonopt_pv += pv
    opt_pv = 0.0
    for vanilla in product_trades[VanillaOption]:
        pv = price_vol_fwd(
            vanilla=vanilla,
            vol=vols[vanilla.for_ccy],
            valuate_date=valuate_date,
            md=md,
        )
        pv_by_trade[vanilla.trade_info.as_key()] = pv
        opt_pv += pv

    return nonopt_pv + opt_pv, pv_by_trade


def calculate_margin(
    ccys: dict[str, list[str]],
    n_sim: NSim,
    valuate_date: datetime.datetime,
    model: MonteCarlo,
    ccy_trades: dict[str, list[Product]],
    md: MarketData,
    vols: dict[str, VolParamSurface],
    pv_by_trade: dict[str, float],
) -> float:
    # margin is calculated per base ccy and summed up
    initial_margin = 0
    pme_params = get_pme_params(ccys)
    # the scenarios are shared for all ccy pairs, for all base ccys
    buckets_count = pme_params["buckets_count"]
    risk_matrix_columns = [
        f"Bucket {num}, Vol {vol}" for num in range(-buckets_count, buckets_count + 1) for vol in ["Down", "Flat", "Up"]
    ]
    extended_table_columns = [f"{price_move:+.0%}" for price_move in pme_params["price_moves"]]

    base_ccy_dfs = []
    for base_ccy, ccy_pairs in ccys.items():
        risk_matrix = _calculate_risk_matrix(
            ccy_pairs=ccy_pairs,
            ccy_trades=ccy_trades,
            vols=vols,
            pme_params=pme_params,
            pnl_column_names=risk_matrix_columns,
            valuate_date=valuate_date,
            model=model,
            n_sim=n_sim,
            md=md,
            pv_by_trade=pv_by_trade,
        )
        extended_table = _calculate_extended_table(
            ccy_pairs=ccy_pairs,
            ccy_trades=ccy_trades,
            vols=vols,
            pme_params=pme_params,
            pnl_column_names=extended_table_columns,
            valuate_date=valuate_date,
            model=model,
            n_sim=n_sim,
            md=md,
            pv_by_trade=pv_by_trade,
        )
        columns = ["ccy_pair"] + risk_matrix_columns
        risk_matrix_sum = numpy.minimum(risk_matrix[columns].groupby("ccy_pair")[risk_matrix_columns].sum(), 0)

        columns = ["ccy_pair"] + extended_table_columns
        extended_table_sum = extended_table[columns].groupby("ccy_pair")[extended_table_columns].sum()
        multiplers = {}
        dampeners = {}
        price_move = numpy.array(pme_params["price_moves"])
        extended_dampener = pme_params["ccy_info"][base_ccy]["extended_dampener"]
        for ccy_pair in ccy_pairs:
            factor = pme_params["ccy_pair_info"][ccy_pair]["extended_table_factor"]
            price_range = pme_params["ccy_pair_info"][ccy_pair]["price_range"]
            multiplers[ccy_pair] = list(factor * price_range / numpy.abs(price_move))
            dampeners[ccy_pair] = list((numpy.maximum(numpy.abs(price_move) / price_range, 1) - 1) * extended_dampener)
        multiplers_df = pandas.DataFrame.from_dict(multiplers, orient="index", columns=extended_table_columns)
        dampeners_df = pandas.DataFrame.from_dict(dampeners, orient="index", columns=extended_table_columns)
        adjusted_pnl = numpy.minimum(extended_table_sum * multiplers_df, 0)
        dampened_pnl = numpy.sign(adjusted_pnl) * (
            numpy.abs(adjusted_pnl) - numpy.minimum(dampeners_df, numpy.abs(adjusted_pnl))
        )

        overall_df = pandas.concat([risk_matrix_sum, dampened_pnl], axis=1)  # rows are ccy pairs
        base_ccy_dfs.append(overall_df)
    # rows are ccy pairs for each base ccy, the ccy pairs should be unique
    df = pandas.concat(base_ccy_dfs)
    sum_ccypair_worst = float(df.min(axis=1).sum())
    sum_scenario = df.sum()
    sum_scenario_worst = float(sum_scenario.min())
    bucket_name = sum_scenario.idxmin()

    logger.info(f"Worst Case Scenario ({bucket_name}): {-sum_scenario_worst:,.2f}")
    initial_margin += -sum_scenario_worst

    # calculate decoupling shock
    decoupling_shock = sum_ccypair_worst - sum_scenario_worst
    logger.info(f"Decoupling Shock: {-decoupling_shock:,.2f}")
    initial_margin += -decoupling_shock

    for base_ccy, ccy_pairs in ccys.items():
        basis_shock = _calculate_basis_shock_margin(
            base_ccy=base_ccy,
            ccy_pairs=ccy_pairs,
            ccy_trades=ccy_trades,
            vols=vols,
            valuate_date=valuate_date,
            md=md,
            pme_params=pme_params,
        )
        logger.info(f"{base_ccy} Basis Shock (IM): {basis_shock:,.2f}")
        initial_margin += basis_shock

        for ccy_pair in ccy_pairs:
            delta_shock = _calculate_delta_shock_margin(
                base_ccy=base_ccy,
                ccy_pair=ccy_pair,
                ccy_trades=ccy_trades,
                vols=vols,
                pme_params=pme_params,
                valuate_date=valuate_date,
                md=md,
            )
            logger.info(f"{ccy_pair} Delta Shock (IM): {delta_shock:,.2f}")
            initial_margin += delta_shock

    return initial_margin * pme_params["mm_factor"]


def format_messages(
    margin_results: MarginResults,
    exchange_results: dict[str, float],
    time_bump: str,
    tolerance: float,
    ccys: list[str],
    scenario: Scenario,
) -> tuple[str, str]:
    alert_msg = []  # appends warning_texts to this

    if time_bump is None:  # only check against live mm/equity if not bumping time
        alert_msg.extend(_verify_against_api(margin_results, exchange_results, tolerance))

    # alert if there exists a mm above equity
    smallest_result = margin_results.below_margins(scenario.bespoke_spot_vol_shocks)
    if smallest_result is not None:
        spot_name = smallest_result.generate_shock_name("spot")
        vol_name = smallest_result.generate_shock_name("vol")
        warning_text = (
            f"ALERT: {ccys}'s MM will be at {smallest_result.margin / 1000:,.0f}k, above equity of"
            f" {smallest_result.equity / 1000:,.0f}k after {spot_name}, {vol_name}"
        )
        alert_msg.append(warning_text)

    main_df = margin_results.generate_dataframe(
        sorted(scenario.spot_shocks, reverse=True), scenario.vol_shocks, ["equity", "margin"]
    )

    time_bump_str = f"+{time_bump}" if time_bump is not None else ""
    opening = f"[deribit-xpm{time_bump_str}] MM Grid for Deribit Options ('000 USDC)\n"
    print_df = main_df / 1000
    print_df = print_df.map("{:,.0f}".format)

    text = prepare_message([f"{print_df}"], opening=opening, newlines=1, markdown=True)
    if alert_msg:
        alert_msg = "<!here> " + prepare_message(alert_msg + [text], newlines=2)
    else:
        alert_msg = ""
    return text, alert_msg


def _get_exchange_results() -> dict[str, float]:
    """
    Call Deribit's API to get the equity and maintenance margin
    """
    deribit = Deribit()
    res = deribit.get_account_summary("BTC")  # any ccy contains the cross equity / maintenance margin
    equity = res["account_balance_review"]["cross_equity"]
    margin = res["account_balance_review"]["cross_maintenance_margin"]
    return {"equity": equity, "margin": margin}


def _verify_against_api(margin_results: MarginResults, exchange_results: dict[str, float], tolerance=0.10) -> list[str]:
    def within_tolerance(exchange_value, calced_value):
        return exchange_value * (1 - tolerance) <= calced_value <= exchange_value * (1 + tolerance)

    margin_result = margin_results.get_margin_result(0, 0)
    alert_msg = []

    # check against equity
    calced_value = margin_result.equity
    exchange_value = exchange_results["equity"]
    if not within_tolerance(exchange_value, calced_value):
        alert_msg.append(
            (
                f"ALERT: Deribit's Equity {exchange_value / 1000:,.0f}k differs from calculated Equity"
                f" {calced_value / 1000:,.0f}k by more than {tolerance:.0%}"
            )
        )

    # check against mm
    calced_value = margin_result.margin
    exchange_value = exchange_results["margin"]
    if not within_tolerance(exchange_value, calced_value):
        alert_msg.append(
            (
                f"ALERT: Deribit's MM {exchange_value / 1000:,.0f}k differs from calculated MM"
                f" {calced_value / 1000:,.0f}k by more than {tolerance:.0%}"
            )
        )
    return alert_msg


def main():
    """Main entry point for the Deribit margin grid calculation."""
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Calculate Deribit Cross Portfolio Margin (XPM) grid"
    )
    parser.add_argument("--alert_channel", type=str, default="test-orbit", help="channel to send alerts to")
    parser.add_argument("--tracking_channel", type=str, default="test-orbit", help="channel to send grid for tracking")
    parser.add_argument("--error_channel", type=str, default="test-orbit", help="channel to send errors to")
    parser.add_argument(
        "--time_bump", type=str, default=None, help="calculate margins for (time_bump) later (e.g. '8h')"
    )
    parser.add_argument("--tolerance", type=float, default=0.1, help="verify calculated margin against exchange")
    parser.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="logging level")
    args = parser.parse_args()

    # Update log level if specified
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    try:
        text, alert_msg = get_deribit_grid_texts(
            setting_name="deribit", time_bump=args.time_bump, tolerance=args.tolerance
        )
        notify_slack(args.tracking_channel, text)
        if alert_msg:
            notify_slack(args.alert_channel, alert_msg)

    except Exception as e:
        logger.exception(f"Error in deribit_grid: {e}")
        notify_slack(args.error_channel, f"<!here> deribit_grid: {e.__class__}: {e}")
        raise e


if __name__ == "__main__":
    main()
