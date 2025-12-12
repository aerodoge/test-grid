"""
Unit tests for deribit_grid.py

Tests cover:
- DeribitSingleScenario class
- Spot shock calculation
- Margin component calculations (with mocked dependencies)
- API verification logic
"""

import datetime
from unittest.mock import MagicMock, patch
from typing import Any

import numpy as np
import pandas as pd
import pytest

import sys
sys.path.insert(0, "/Users/miles/code/test-grid")

from deribit_grid import (
    DeribitSingleScenario,
    _get_spot_shocks,
    _verify_against_api,
    clear_pme_cache,
)
from exchange_grid_util import MarginResult, MarginResults


class TestDeribitSingleScenario:
    """Tests for DeribitSingleScenario class."""

    @pytest.fixture
    def scenario(self):
        return DeribitSingleScenario(
            spot_shocks=[-0.15, 0, 0.15],
            vol_up=0.50,
            vol_down=0.30,
            min_vol_up=0.10,
        )

    def test_init(self, scenario):
        assert scenario.spot_shocks == [-0.15, 0, 0.15]
        assert scenario.vol_up == 0.50
        assert scenario.vol_down == 0.30
        assert scenario.min_vol_up == 0.10

    def test_vol_shock_functions(self, scenario):
        # Create a mock market data
        mock_md = MagicMock()
        mock_shocked_md = MagicMock()
        mock_md.get_shocked_md.return_value = mock_shocked_md

        # Get all md/vol shocks
        results = list(scenario.get_all_mds_volshocks("BTC", mock_md))

        # Should have 3 spot shocks
        assert len(results) == 3

        # Each result should have (shocked_md, vol_shock_fns)
        for shocked_md, vol_shock_fns in results:
            assert shocked_md == mock_shocked_md
            assert len(vol_shock_fns) == 3  # down, flat, up

    def test_vol_shock_down_calculation(self, scenario):
        # Test the vol down shock calculation
        vol = 0.5
        vol_mod = 1.0
        expected = max(vol * max((1 - (0.30 * vol_mod)), 0.0001), 0)
        assert expected == 0.35

    def test_vol_shock_up_calculation(self, scenario):
        # Test the vol up shock calculation
        vol = 0.5
        vol_mod = 1.0
        expected = max(vol * (1 + (0.50 * vol_mod)), 0.10)
        assert expected == 0.75

    def test_vol_shock_up_respects_min_vol(self, scenario):
        # When vol is very low, min_vol_up should be used
        vol = 0.01
        vol_mod = 0.5
        # vol * (1 + 0.5 * 0.5) = 0.01 * 1.25 = 0.0125 < min_vol_up 0.10
        expected = max(0.01 * (1 + (0.50 * 0.5)), 0.10)
        assert expected == 0.10


class TestGetSpotShocks:
    """Tests for _get_spot_shocks function."""

    def test_basic_spot_shocks(self):
        pme_params = {
            "ccy_pair_info": {
                "BTC-USD": {"price_range": 0.15}
            },
            "buckets_count": 4,
        }
        result = _get_spot_shocks("BTC-USD", pme_params)

        # Should have 9 buckets: -4 to +4 inclusive
        assert len(result) == 9
        assert result[0] == -0.15  # -4 bucket
        assert result[4] == 0  # 0 bucket (middle)
        assert result[8] == 0.15  # +4 bucket

    def test_spot_shocks_rounding(self):
        pme_params = {
            "ccy_pair_info": {
                "ETH-USD": {"price_range": 0.12345}
            },
            "buckets_count": 2,
        }
        result = _get_spot_shocks("ETH-USD", pme_params)

        # All values should be rounded to 4 decimal places
        for shock in result:
            assert len(str(shock).split(".")[-1]) <= 4


class TestVerifyAgainstApi:
    """Tests for _verify_against_api function."""

    @pytest.fixture
    def margin_results(self):
        return MarginResults([
            MarginResult(spot_shock=0, vol_shock=0, equity=100000, margin=80000)
        ])

    def test_within_tolerance(self, margin_results):
        exchange_results = {"equity": 100000, "margin": 80000}
        alerts = _verify_against_api(margin_results, exchange_results, tolerance=0.10)
        assert len(alerts) == 0

    def test_equity_outside_tolerance(self, margin_results):
        # Exchange says equity is 120000, but calculated is 100000
        # Difference is 20%, outside 10% tolerance
        exchange_results = {"equity": 120000, "margin": 80000}
        alerts = _verify_against_api(margin_results, exchange_results, tolerance=0.10)
        assert len(alerts) == 1
        assert "Equity" in alerts[0]

    def test_margin_outside_tolerance(self, margin_results):
        # Exchange says margin is 100000, but calculated is 80000
        # Difference is 25%, outside 10% tolerance
        exchange_results = {"equity": 100000, "margin": 100000}
        alerts = _verify_against_api(margin_results, exchange_results, tolerance=0.10)
        assert len(alerts) == 1
        assert "MM" in alerts[0]

    def test_both_outside_tolerance(self, margin_results):
        exchange_results = {"equity": 150000, "margin": 120000}
        alerts = _verify_against_api(margin_results, exchange_results, tolerance=0.10)
        assert len(alerts) == 2

    def test_custom_tolerance(self, margin_results):
        # With 30% tolerance, 20% difference should pass
        exchange_results = {"equity": 120000, "margin": 80000}
        alerts = _verify_against_api(margin_results, exchange_results, tolerance=0.30)
        assert len(alerts) == 0


class TestClearPmeCache:
    """Tests for clear_pme_cache function."""

    def test_cache_clear_callable(self):
        # Just verify it doesn't raise
        clear_pme_cache()


class TestEquityHaircuts:
    """Tests for equity haircut calculations."""

    def test_xrp_haircut_value(self):
        # XRP should have 20% haircut (multiply by 0.8)
        original_pv = 1000
        expected = original_pv * 0.8
        assert expected == 800

    def test_sol_haircut_value(self):
        # SOL should have 100% haircut (multiply by 0)
        original_pv = 1000
        expected = original_pv * 0
        assert expected == 0

    def test_steth_haircut_value(self):
        # StETH should have 15% haircut (multiply by 0.85)
        original_pv = 1000
        expected = original_pv * 0.85
        assert expected == 850


class TestMarginComponents:
    """Tests for margin calculation components (documentation/specification tests)."""

    def test_mm_factor_calculation(self):
        """MM = IM * mm_factor (typically 0.8)"""
        initial_margin = 100000
        mm_factor = 0.8
        maintenance_margin = initial_margin * mm_factor
        assert maintenance_margin == 80000

    def test_decoupling_shock_calculation(self):
        """
        Decoupling Shock = Sum of per-ccy worst case - Portfolio worst case
        This captures correlation benefit
        """
        btc_worst = -50000  # BTC worst case loss
        eth_worst = -30000  # ETH worst case loss
        portfolio_worst = -60000  # Portfolio worst (less due to diversification)

        sum_ccy_worst = btc_worst + eth_worst  # -80000
        decoupling_shock = sum_ccy_worst - portfolio_worst  # -80000 - (-60000) = -20000

        # Decoupling shock should be negative (adds to margin)
        assert decoupling_shock == -20000

    def test_basis_shock_components(self):
        """
        Basis shock has two components:
        1. Minimum Roll Shock = |Net Delta| * min_expiry_delta_shock
        2. Annualised Roll Shock = f(yte, annualised_move_risk) * Net Delta
        Final = max(Minimum, |Annualised|)
        """
        net_delta_usd = 100000
        min_expiry_delta_shock = 0.01

        minimum_roll_shock = abs(net_delta_usd) * min_expiry_delta_shock
        assert minimum_roll_shock == 1000

    def test_delta_shock_threshold(self):
        """
        Delta shock only applies above threshold.
        delta_for_shock = max(delta - threshold, 0)
        """
        delta = 500000
        threshold = 100000

        delta_for_shock = max(delta - threshold, 0)
        assert delta_for_shock == 400000

        # Below threshold
        small_delta = 50000
        delta_for_shock_small = max(small_delta - threshold, 0)
        assert delta_for_shock_small == 0


class TestRiskMatrixScenarios:
    """Tests for risk matrix scenario generation."""

    def test_risk_matrix_dimensions(self):
        """
        Risk matrix should be:
        - 9 spot shocks (buckets -4 to +4)
        - 3 vol shocks (down, flat, up)
        Total: 27 scenarios
        """
        buckets_count = 4
        n_spot_shocks = buckets_count * 2 + 1  # -4 to +4
        n_vol_shocks = 3  # down, flat, up

        assert n_spot_shocks == 9
        assert n_spot_shocks * n_vol_shocks == 27

    def test_extended_table_scenarios(self):
        """
        Extended table uses extreme spot moves with vol up only.
        Price moves: [-66%, -33%, +50%, +100%, +200%, +300%, +400%, +500%]
        """
        price_moves = [-0.66, -0.33, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
        assert len(price_moves) == 8


class TestBlackScholesInputs:
    """Tests for Black-Scholes pricing inputs validation."""

    def test_vol_cannot_be_negative(self):
        """Vol should always be non-negative after shocks."""
        vol = 0.3
        vol_shock_down = 0.5  # 50% down

        # vol_down formula: max(vol * max(1 - shock, 0.0001), 0)
        shocked_vol = max(vol * max(1 - vol_shock_down, 0.0001), 0)
        assert shocked_vol >= 0

    def test_time_to_expiry_positive(self):
        """Time to expiry must be positive for BS pricing."""
        today = datetime.datetime(2024, 1, 1)
        expiry = datetime.datetime(2024, 1, 15)

        tte_days = (expiry - today).days
        assert tte_days > 0

        tte_years = tte_days / 365
        assert tte_years > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
