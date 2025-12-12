"""
Pytest configuration and shared fixtures for Deribit Margin Grid tests.
"""

import datetime
from unittest.mock import MagicMock
import pytest


@pytest.fixture
def mock_market_data():
    """Create a mock MarketData object."""
    md = MagicMock()
    md.get_spot.return_value = 42000.0
    md.get_fwd.return_value = 42100.0
    md.get_shocked_md.return_value = md
    return md


@pytest.fixture
def mock_vol_surface():
    """Create a mock VolParamSurface object."""
    vol = MagicMock()
    param = MagicMock()
    param.get_vol.return_value = 0.65
    vol.get_param.return_value = param
    vol.get_spread_surface.return_value = vol
    return vol


@pytest.fixture
def sample_valuate_date():
    """Standard valuation date for tests."""
    return datetime.datetime(2024, 1, 15, 8, 0, 0)


@pytest.fixture
def sample_expiry_date():
    """Standard expiry date for tests."""
    return datetime.datetime(2024, 2, 15, 8, 0, 0)


@pytest.fixture
def sample_pme_params():
    """Sample PME parameters matching Deribit's structure."""
    return {
        "ccy_info": {
            "BTC": {
                "annualised_move_risk": 0.5,
                "min_expiry_delta_shock": 0.01,
                "extended_dampener": 0.1,
            },
            "ETH": {
                "annualised_move_risk": 0.6,
                "min_expiry_delta_shock": 0.015,
                "extended_dampener": 0.12,
            },
        },
        "ccy_pair_info": {
            "BTC-USD": {
                "price_range": 0.15,
                "vol_up": 0.50,
                "vol_down": 0.30,
                "min_vol_up": 0.10,
                "st_vega_power": 0.5,
                "lt_vega_power": 0.3,
                "max_delta_shock": 50000,
                "delta_total_liquid_shock_threshold": 100000,
                "increment": 0.0001,
                "extended_table_factor": 1.5,
            },
            "ETH-USD": {
                "price_range": 0.20,
                "vol_up": 0.55,
                "vol_down": 0.35,
                "min_vol_up": 0.12,
                "st_vega_power": 0.5,
                "lt_vega_power": 0.3,
                "max_delta_shock": 30000,
                "delta_total_liquid_shock_threshold": 50000,
                "increment": 0.0001,
                "extended_table_factor": 1.5,
            },
        },
        "buckets_count": 4,
        "mm_factor": 0.8,
        "price_moves": [-0.66, -0.33, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0],
    }


@pytest.fixture
def mock_deribit_api():
    """Mock Deribit API client."""
    deribit = MagicMock()

    # Mock get_account_summary response
    deribit.get_account_summary.return_value = {
        "account_balance_review": {
            "cross_equity": 150000,
            "cross_maintenance_margin": 120000,
        }
    }

    # Mock get_all_positions response
    mock_portfolio = MagicMock()
    mock_portfolio.trades = []
    deribit.get_all_positions.return_value = mock_portfolio

    return deribit


@pytest.fixture
def mock_mongodb():
    """Mock MongoDB client."""
    db = MagicMock()
    db.get_setting.return_value = {
        "ccys": {
            "BTC": ["BTC-USD"],
            "ETH": ["ETH-USD"],
        },
        "md_name": "prod",
        "n_sim": 10000,
        "spot_shocks": [-0.15, -0.05, 0, 0.05, 0.15],
        "vol_shocks": [-0.3, 0, 0.3],
        "spots_vols": [],
        "liquid_threshold_spot": 0.1,
        "margin_discount": 0.95,
    }
    return db


class MockCash:
    """Mock Cash product for testing."""

    def __init__(self, notional: float, ccy: str):
        self.notional = notional
        self.ccy = ccy
        self.trade_info = MagicMock()
        self.trade_info.as_key.return_value = f"cash_{ccy}_{notional}"

    def pv_mc(self, valuate_date, md, model):
        spot = md.get_spot("USD", self.ccy)
        return self.notional * spot

    def delta_ccys(self):
        return [self.ccy]


class MockVanillaOption:
    """Mock VanillaOption product for testing."""

    def __init__(
        self,
        notional: float,
        strike: float,
        expiry: datetime.datetime,
        cp: int,
        for_ccy: str = "BTC",
        dom_ccy: str = "USD",
        settlement_ccy: str = "BTC",
    ):
        self.notional = notional
        self.strike = strike
        self.expiry = expiry
        self.cp = cp  # 1 for CALL, -1 for PUT
        self.for_ccy = for_ccy
        self.dom_ccy = dom_ccy
        self.settlement_ccy = settlement_ccy
        self.trade_info = MagicMock()
        self.trade_info.as_key.return_value = f"opt_{for_ccy}_{strike}_{notional}"

    def delta_ccys(self):
        return [self.for_ccy]


class MockFuture:
    """Mock Future product for testing."""

    def __init__(
        self,
        notional: float,
        strike: float,
        expiry: datetime.datetime,
        ccy: str = "BTC",
        dom_ccy: str = "USD",
        settlement_ccy: str = "BTC",
    ):
        self.notional = notional
        self.strike = strike
        self.expiry = expiry
        self.ccy = ccy
        self.dom_ccy = dom_ccy
        self.settlement_ccy = settlement_ccy
        self.trade_info = MagicMock()
        self.trade_info.as_key.return_value = f"fut_{ccy}_{strike}_{notional}"

    def pv_mc(self, valuate_date, md, model):
        spot = md.get_spot(self.dom_ccy, self.ccy)
        return self.notional * (spot - self.strike)

    def delta_ccys(self):
        return [self.ccy]


class MockPerpetual:
    """Mock Perpetual product for testing."""

    def __init__(self, notional: float, ccy: str = "BTC"):
        self.notional = notional
        self.ccy = ccy
        self.trade_info = MagicMock()
        self.trade_info.as_key.return_value = f"perp_{ccy}_{notional}"

    def pv_mc(self, valuate_date, md, model):
        spot = md.get_spot("USD", self.ccy)
        return self.notional * spot

    def delta_ccys(self):
        return [self.ccy]


@pytest.fixture
def mock_cash():
    return MockCash


@pytest.fixture
def mock_option():
    return MockVanillaOption


@pytest.fixture
def mock_future():
    return MockFuture


@pytest.fixture
def mock_perpetual():
    return MockPerpetual
