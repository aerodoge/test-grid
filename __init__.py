"""
Deribit Cross Portfolio Margin (XPM) Calculation Engine

This module provides tools for calculating and monitoring margin requirements
for cryptocurrency derivatives positions on Deribit exchange.

Main components:
- deribit_grid: Core margin and equity calculation engine
- exchange_grid_util: Supporting utilities and data structures

Example usage:
    from deribit_margin_grid import get_deribit_grid_texts, calculate_margin, calculate_equity

    # Get margin grid with alerts
    text, alert_msg = get_deribit_grid_texts(
        setting_name="deribit",
        time_bump=None,
        tolerance=0.1
    )
"""

__version__ = "1.0.0"
__author__ = "Orbit Trading"

from .deribit_grid import (
    DeribitSingleScenario,
    calculate_equity,
    calculate_margin,
    clear_pme_cache,
    format_messages,
    get_deribit_grid_texts,
    get_pme_params,
)
from .exchange_grid_util import (
    MarginResult,
    MarginResults,
    Scenario,
    expected_portfolio,
    generate_shock_name,
    get_pricing_params,
    prepare_message,
    price_vol,
    price_vol_fwd,
    separate_expiry_portfolio,
    shock_vols,
    trades_by_ccy,
    trades_by_product,
)

__all__ = [
    # Version info
    "__version__",
    "__author__",
    # Main calculation functions
    "get_deribit_grid_texts",
    "calculate_equity",
    "calculate_margin",
    "get_pme_params",
    "clear_pme_cache",
    "format_messages",
    # Classes
    "DeribitSingleScenario",
    "Scenario",
    "MarginResult",
    "MarginResults",
    # Utility functions
    "get_pricing_params",
    "trades_by_product",
    "trades_by_ccy",
    "expected_portfolio",
    "prepare_message",
    "price_vol",
    "price_vol_fwd",
    "separate_expiry_portfolio",
    "shock_vols",
    "generate_shock_name",
]
