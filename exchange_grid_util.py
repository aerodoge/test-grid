from collections import defaultdict
import datetime
from itertools import product
from typing import Callable

import pandas

from quant.black_scholes import bs_price
from quant.date_util import date_add_tenor, get_today, year_fraction
from quant.firestore import Firestore
from quant.market_data import MarketData
from quant.model import MonteCarlo, NSim
from quant.portfolio import Portfolio
from quant.product import Future, Product, Cash, CashFlow, VanillaOption
from quant.vol_model.vol_surface import VolParamSurface
import opb


class Scenario:
    def __init__(
        self,
        spot_shocks: list[float],
        vol_shocks: list[float],
        bespoke_spot_vol_shocks: list[tuple[float, float]],
    ) -> None:
        # define the grid of spot-vol shocks to calculate and display
        self.spot_shocks = spot_shocks
        self.vol_shocks = vol_shocks
        self.spot_vol_grid = list(product(self.spot_shocks, self.vol_shocks))
        self.bespoke_spot_vol_shocks = bespoke_spot_vol_shocks

    def get_all_md_vols(
        self,
        ccys: list[str],
        base_md: MarketData,
        base_vol: dict[str, VolParamSurface],
        with_base_vol: bool = True,
    ):
        if with_base_vol:
            # define the spot-vol shocks to calculate and check
            def add_zero_vols(spots_vols: list[tuple[float, float]]):
                """
                For each unique spot value in `spots_vols` of (spot, vol) tuples,
                ensure that there is a corresponding (spot, 0) tuple, adding it if necessary,
                and returns the updated list, sorted in ascending order
                """
                existing_spots = {spot for spot, _ in spots_vols}
                missing_spot_vols = {(spot, 0) for spot in existing_spots}
                updated_spots_vols = set(spots_vols)
                updated_spots_vols.update(missing_spot_vols)
                return sorted(updated_spots_vols)

            bespoke_spot_vol_shocks = add_zero_vols(self.bespoke_spot_vol_shocks)
        else:
            bespoke_spot_vol_shocks = self.bespoke_spot_vol_shocks

        combined_list = self.spot_vol_grid + bespoke_spot_vol_shocks
        all_spots = sorted(set(spot for spot, _ in combined_list))
        all_vols = sorted(set(vol for _, vol in combined_list))

        mds = {spot_shock: base_md.get_shocked_md(spot_shock, ccys) for spot_shock in all_spots}
        vols = {
            vol_shock: {
                ccy: ccy_vol.get_spread_surface(ccy, multiplicative=True, vol=vol_shock)
                for ccy, ccy_vol in base_vol.items()
            }
            for vol_shock in all_vols
        }
        return [(spot_shock, vol_shock, mds[spot_shock], vols[vol_shock]) for spot_shock, vol_shock in combined_list]


class MarginResult:
    def __init__(self, spot_shock: float, vol_shock: float, equity: float, margin: float):
        self.spot_shock = spot_shock
        self.vol_shock = vol_shock
        self.equity = equity
        self.margin = margin

    def __lt__(self, other):
        if isinstance(other, MarginResult):
            if abs(self.spot_shock) == abs(other.spot_shock):
                if abs(self.vol_shock) == abs(other.vol_shock):
                    return self.margin < other.margin
                else:
                    return abs(self.vol_shock) < abs(other.vol_shock)
            else:
                return abs(self.spot_shock) < abs(other.spot_shock)
        return NotImplementedError

    def below_threshold(self, threshold: float) -> bool:
        """Check if equity is below the given threshold."""
        return self.equity < threshold

    def below_margin(self, margin_mult: float = 1) -> bool:
        """Check if equity is below the margin value."""
        return self.below_threshold(self.margin * margin_mult)

    def generate_shock_name(self, param="spot") -> str:
        assert param in ["spot", "vol"], "`param` must be 'spot' or 'vol'."
        if param == "spot":
            return generate_shock_name(self.spot_shock, param)
        elif param == "vol":
            return generate_shock_name(self.vol_shock, param)


class MarginResults:
    def __init__(self, results: list[MarginResult]):
        # Initialize results as a dictionary keyed by (spot_shock, vol_shock) tuples.
        self.results = {(result.spot_shock, result.vol_shock): result for result in results}

    def _find_smallest_result(
        self, spots_vols: list[tuple[float, float]], condition_fn: Callable[[MarginResult], bool]
    ) -> MarginResult | None:
        """Find the smallest MarginResult based on the given condition function."""
        filtered_results = [self.results[spot_vol] for spot_vol in spots_vols if condition_fn(self.results[spot_vol])]
        return min(filtered_results, default=None)

    def below_threshold(self, spots_vols: list[tuple[float, float]], threshold: float) -> MarginResult | None:
        """Find the MarginResult where equity is below the specified threshold."""
        return self._find_smallest_result(spots_vols, lambda r: r.below_threshold(threshold))

    def below_margins(self, spots_vols: list[tuple[float, float]], margin_mult: float = 1) -> MarginResult | None:
        """Find the MarginResult where equity is below its margin."""
        return self._find_smallest_result(spots_vols, lambda r: r.below_margin(margin_mult=margin_mult))

    def get_margin_result(self, spot_shock: float, vol_shock: float) -> MarginResult:
        return self.results[(spot_shock, vol_shock)]

    def generate_dict(
        self, spot_shocks: list[float], vol_shocks: list[float], attribute_name="equity"
    ) -> dict[float, dict[float, MarginResult]]:
        results = {
            vol_shock: {
                spot_shock: getattr(self.get_margin_result(spot_shock, vol_shock), attribute_name)
                for spot_shock in spot_shocks
            }
            for vol_shock in vol_shocks
        }
        return results

    def generate_dataframe(
        self, spot_shocks: list[float], vol_shocks: list[float], attribute_names: str | list[str] = ["equity", "margin"]
    ) -> pandas.DataFrame:
        if isinstance(attribute_names, str):
            attribute_names = [attribute_names]
        dataframes = []
        for attribute_name in attribute_names:
            results = self.generate_dict(spot_shocks, vol_shocks, attribute_name)
            renamed_results = {
                generate_shock_name(vol_shock, "vol"): {
                    generate_shock_name(spot_shock, "spot"): value for spot_shock, value in vol_dict.items()
                }
                for vol_shock, vol_dict in results.items()
            }
            dataframes.append(pandas.DataFrame(renamed_results))
        df = pandas.concat(dataframes, keys=attribute_names, axis=1)
        return df


def expected_portfolio(
    portfolio: Portfolio, valuate_date: datetime.datetime, md: MarketData, time_bump: str
) -> Portfolio:
    def calculate_expected_cash(expiring_pf: Portfolio) -> list[Cash]:
        """Return a list of Cash that is expected to be added to the post-expiry portfolio"""
        cash = defaultdict(lambda: 0.0)
        for t in expiring_pf.trades:
            if isinstance(t, (VanillaOption, Future)):
                for_ccy = t.for_ccy if isinstance(t, VanillaOption) else t.ccy
                spot = md.get_spot(t.dom_ccy, for_ccy)
                if isinstance(t, VanillaOption):
                    cp_payoff = (spot - t.strike) if t.cp == opb.common_pb2.CALL else (t.strike - spot)
                    dom_payoff = t.notional * max(cp_payoff, 0)
                elif isinstance(t, Future):
                    dom_payoff = t.notional * (spot - t.strike)

                if t.settlement_ccy == t.dom_ccy:
                    cash[t.settlement_ccy] += dom_payoff
                elif t.settlement_ccy == for_ccy:
                    cash[t.settlement_ccy] += dom_payoff / t.strike
            elif isinstance(t, CashFlow):
                cash[t.ccy] += t.notional
        return [Cash(notl, ccy) for ccy, notl in cash.items()]

    cutoff_date = date_add_tenor(t0=valuate_date, tenor=time_bump)
    expiring_pf, portfolio = separate_expiry_portfolio(portfolio, cutoff_date)
    expected_cash = calculate_expected_cash(expiring_pf)
    portfolio.trades.extend(expected_cash)

    return portfolio


def generate_shock_name(shock: float, param="spot") -> str:
    assert param in ["spot", "vol"], "`param` must be 'spot' or 'vol'."
    if param == "spot":
        letter = "S"
    elif param == "vol":
        letter = "V"
    return f"{letter} {shock * 100:+.0f}%"


def get_pricing_params(
    ccys: list[str],
    md_name: str = "prod",
    n_sim: NSim = NSim(100_000),
    vol_type: str = "SLV",
    drop_cash_flow: bool = True,
    use_shifted: bool = False,
    kalman_vol_kind: dict[str, dict[str, str]] = {},
):
    """
    This returns the parameters required by `pv_mc` for pricing purposes
    (i.e. a trade that has not happened / not booked),
    and also a dictionary of {ccys: VolParamSurface} for `pv_analytical`.
    Returns exact time used to create market data for pricing use.
    """
    today = get_today()
    md = MarketData.create_from_setting_name(valuate_date=today, setting=md_name)
    model = MonteCarlo(
        vol_type=vol_type,
        n_sim=n_sim.default,
        drop_cash_flow=drop_cash_flow,
        use_shifted=use_shifted,
    )
    fs = Firestore()
    vols = {}
    for ccy in ccys:
        override = kalman_vol_kind.get(ccy, {})
        kalman_kind = override.get("kind", "svik")
        collection = override.get("collection", "kalman")
        vols[ccy] = fs.get_kalman_data(ccy=ccy, collection=collection, kind=kalman_kind)

    return today, md, model, n_sim, vols


def trades_by_product(trades: list[Product]) -> dict[type[Product], list[Product]]:
    product_trades = defaultdict(list)
    for trade in trades:
        product_trades[type(trade)].append(trade)
    return product_trades


def trades_by_ccy(trades: list[Product]) -> dict[str, list[Product]]:
    ccy_trades = defaultdict(list)
    for trade in trades:
        for delta_ccy in trade.delta_ccys():
            ccy_trades[delta_ccy].append(trade)
    return ccy_trades


def prepare_message(list_of_text: list, opening: str | None = None, newlines: int = 1, markdown: bool = False) -> str:
    final_text = []
    body = []
    line_separator = "\n" * newlines
    if opening:
        final_text.append(opening)
    body.extend(list_of_text)
    body = line_separator.join(body)

    # markdown only for body text that contains data
    if markdown:
        body = f"```\n{body}```\n"
    final_text.extend([body])
    return line_separator.join(final_text)


def price_vol(
    vanilla: VanillaOption,
    vol: VolParamSurface,
    valuate_date: datetime.datetime,
    fwd: float,
) -> float:
    """
    Helper function to price 1 unit of `vanilla` using vol in "vol" and forward from "md"
    """
    t = year_fraction(valuate_date, vanilla.expiry)
    p = vol.get_param(vanilla.expiry)
    v = p.get_vol(fwd, vanilla.strike, t)
    return bs_price(fwd, vanilla.strike, t, v, 0, 0, vanilla.cp)


def price_vol_fwd(
    vanilla: VanillaOption, vol: VolParamSurface, valuate_date: datetime.datetime, md: MarketData
) -> float:
    """
    Wrapper function to price `vanilla` using vol in "vol" and forward from "md"
    """
    fwd = md.get_fwd(dom_ccy=vanilla.dom_ccy, for_ccy=vanilla.for_ccy, date=vanilla.expiry)
    return vanilla.notional * price_vol(vanilla=vanilla, vol=vol, valuate_date=valuate_date, fwd=fwd)


def separate_expiry_portfolio(portfolio: Portfolio, date: datetime.datetime) -> tuple[Portfolio, Portfolio]:
    """
    Separate a portfolio into two:
    - one with products with expiry date before or on `date`;
    - the other with expiry dates after `date` (and "no_expiry" products)
    """
    before_trades = []
    after_trades = []
    date_pf = portfolio.by_expiry(keep_no_expiry=True)
    for d, pf in date_pf.items():
        if d == "no_expiry":  # sort into "after"
            after_trades.extend(pf.trades)
        elif d <= date:
            before_trades.extend(pf.trades)
        else:
            after_trades.extend(pf.trades)
    return Portfolio(before_trades), Portfolio(after_trades)


def shock_vols(init_vol_surface: VolParamSurface, vol_shock: float) -> VolParamSurface:
    """
    Shock the vol in the vol surface multiplicatively
    """
    vol_surface = init_vol_surface.copy()
    for param in vol_surface.params:
        vol_param_name = param.vol_param_name
        assert vol_param_name is not None, f"vol_param_name is not set for {type(init_vol_surface).__name__}."
        old_vol = param.get_param(vol_param_name)
        param.set_param(vol_param_name, old_vol * (1 + vol_shock))
    return vol_surface


def assert_worst_pnl(worst_pnl, tolerance=1e-8):
    assert worst_pnl <= tolerance, f"worst_pnl should be <= {tolerance}, got {worst_pnl}"
