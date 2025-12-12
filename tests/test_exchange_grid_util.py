"""
Unit tests for exchange_grid_util.py

Tests cover:
- Scenario class and shock generation
- MarginResult and MarginResults classes
- Utility functions (generate_shock_name, trades_by_*, prepare_message)
"""

import datetime
from unittest.mock import MagicMock, patch

import pandas
import pytest

# Import from the module under test
import sys
sys.path.insert(0, "/Users/miles/code/test-grid")

from exchange_grid_util import (
    MarginResult,
    MarginResults,
    Scenario,
    generate_shock_name,
    prepare_message,
    separate_expiry_portfolio,
    shock_vols,
    trades_by_ccy,
    trades_by_product,
)


class TestGenerateShockName:
    """Tests for generate_shock_name function."""

    def test_spot_positive_shock(self):
        result = generate_shock_name(0.15, "spot")
        assert result == "S +15%"

    def test_spot_negative_shock(self):
        result = generate_shock_name(-0.10, "spot")
        assert result == "S -10%"

    def test_spot_zero_shock(self):
        result = generate_shock_name(0, "spot")
        assert result == "S +0%"

    def test_vol_positive_shock(self):
        result = generate_shock_name(0.30, "vol")
        assert result == "V +30%"

    def test_vol_negative_shock(self):
        result = generate_shock_name(-0.20, "vol")
        assert result == "V -20%"

    def test_invalid_param_raises(self):
        with pytest.raises(AssertionError):
            generate_shock_name(0.1, "invalid")


class TestMarginResult:
    """Tests for MarginResult class."""

    def test_init(self):
        result = MarginResult(spot_shock=0.1, vol_shock=0.2, equity=100000, margin=80000)
        assert result.spot_shock == 0.1
        assert result.vol_shock == 0.2
        assert result.equity == 100000
        assert result.margin == 80000

    def test_below_threshold_true(self):
        result = MarginResult(spot_shock=0, vol_shock=0, equity=50000, margin=80000)
        assert result.below_threshold(60000) is True

    def test_below_threshold_false(self):
        result = MarginResult(spot_shock=0, vol_shock=0, equity=100000, margin=80000)
        assert result.below_threshold(60000) is False

    def test_below_margin_true(self):
        result = MarginResult(spot_shock=0, vol_shock=0, equity=70000, margin=80000)
        assert result.below_margin() is True

    def test_below_margin_false(self):
        result = MarginResult(spot_shock=0, vol_shock=0, equity=100000, margin=80000)
        assert result.below_margin() is False

    def test_below_margin_with_multiplier(self):
        result = MarginResult(spot_shock=0, vol_shock=0, equity=85000, margin=80000)
        # equity 85000 < margin * 1.1 = 88000
        assert result.below_margin(margin_mult=1.1) is True
        # equity 85000 > margin * 1.0 = 80000
        assert result.below_margin(margin_mult=1.0) is False

    def test_generate_shock_name_spot(self):
        result = MarginResult(spot_shock=0.15, vol_shock=0.3, equity=100000, margin=80000)
        assert result.generate_shock_name("spot") == "S +15%"

    def test_generate_shock_name_vol(self):
        result = MarginResult(spot_shock=0.15, vol_shock=0.3, equity=100000, margin=80000)
        assert result.generate_shock_name("vol") == "V +30%"

    def test_comparison_by_spot_shock(self):
        r1 = MarginResult(spot_shock=0.1, vol_shock=0, equity=100000, margin=80000)
        r2 = MarginResult(spot_shock=0.2, vol_shock=0, equity=100000, margin=80000)
        assert r1 < r2

    def test_comparison_by_vol_shock_same_spot(self):
        r1 = MarginResult(spot_shock=0.1, vol_shock=0.1, equity=100000, margin=80000)
        r2 = MarginResult(spot_shock=0.1, vol_shock=0.2, equity=100000, margin=80000)
        assert r1 < r2

    def test_comparison_by_margin_same_shocks(self):
        r1 = MarginResult(spot_shock=0.1, vol_shock=0.1, equity=100000, margin=70000)
        r2 = MarginResult(spot_shock=0.1, vol_shock=0.1, equity=100000, margin=80000)
        assert r1 < r2


class TestMarginResults:
    """Tests for MarginResults class."""

    @pytest.fixture
    def sample_results(self):
        return MarginResults([
            MarginResult(spot_shock=0, vol_shock=0, equity=100000, margin=80000),
            MarginResult(spot_shock=0.1, vol_shock=0, equity=95000, margin=85000),
            MarginResult(spot_shock=-0.1, vol_shock=0, equity=105000, margin=75000),
            MarginResult(spot_shock=0, vol_shock=0.3, equity=90000, margin=90000),
            MarginResult(spot_shock=0, vol_shock=-0.3, equity=110000, margin=70000),
        ])

    def test_get_margin_result(self, sample_results):
        result = sample_results.get_margin_result(0, 0)
        assert result.equity == 100000
        assert result.margin == 80000

    def test_get_margin_result_with_shock(self, sample_results):
        result = sample_results.get_margin_result(0.1, 0)
        assert result.equity == 95000

    def test_below_threshold(self, sample_results):
        spots_vols = [(0, 0.3)]  # equity 90000
        result = sample_results.below_threshold(spots_vols, 95000)
        assert result is not None
        assert result.equity == 90000

    def test_below_threshold_none(self, sample_results):
        spots_vols = [(0, -0.3)]  # equity 110000
        result = sample_results.below_threshold(spots_vols, 95000)
        assert result is None

    def test_below_margins(self, sample_results):
        spots_vols = [(0, 0.3)]  # equity 90000, margin 90000
        # With margin_mult=1.0, equity 90000 is not below margin 90000
        result = sample_results.below_margins(spots_vols, margin_mult=1.0)
        assert result is None

    def test_below_margins_with_multiplier(self, sample_results):
        spots_vols = [(0, 0.3)]  # equity 90000, margin 90000
        # With margin_mult=1.1, equity 90000 < margin*1.1 = 99000
        result = sample_results.below_margins(spots_vols, margin_mult=1.1)
        assert result is not None

    def test_generate_dict(self, sample_results):
        spot_shocks = [0, 0.1]
        vol_shocks = [0]
        result = sample_results.generate_dict(spot_shocks, vol_shocks, "equity")
        assert result[0][0] == 100000
        assert result[0][0.1] == 95000

    def test_generate_dataframe(self, sample_results):
        spot_shocks = [0, 0.1]
        vol_shocks = [0]
        df = sample_results.generate_dataframe(spot_shocks, vol_shocks, "equity")
        assert isinstance(df, pandas.DataFrame)


class TestScenario:
    """Tests for Scenario class."""

    def test_init(self):
        scenario = Scenario(
            spot_shocks=[-0.1, 0, 0.1],
            vol_shocks=[-0.3, 0, 0.3],
            bespoke_spot_vol_shocks=[(0.05, 0.1)],
        )
        assert scenario.spot_shocks == [-0.1, 0, 0.1]
        assert scenario.vol_shocks == [-0.3, 0, 0.3]
        assert len(scenario.spot_vol_grid) == 9  # 3x3

    def test_spot_vol_grid_contains_all_combinations(self):
        scenario = Scenario(
            spot_shocks=[-0.1, 0.1],
            vol_shocks=[-0.3, 0.3],
            bespoke_spot_vol_shocks=[],
        )
        expected = [(-0.1, -0.3), (-0.1, 0.3), (0.1, -0.3), (0.1, 0.3)]
        assert set(scenario.spot_vol_grid) == set(expected)


class TestPrepareMessage:
    """Tests for prepare_message function."""

    def test_simple_message(self):
        result = prepare_message(["Hello", "World"])
        assert result == "Hello\nWorld"

    def test_with_opening(self):
        result = prepare_message(["Line 1", "Line 2"], opening="Header:")
        assert "Header:" in result
        assert "Line 1" in result

    def test_with_markdown(self):
        result = prepare_message(["Data"], markdown=True)
        assert "```" in result

    def test_with_newlines(self):
        result = prepare_message(["A", "B"], newlines=2)
        assert "\n\n" in result


class TestTradesByProduct:
    """Tests for trades_by_product function."""

    def test_empty_trades(self):
        result = trades_by_product([])
        assert len(result) == 0

    def test_groups_by_type(self):
        # Create mock trades with different types
        mock_cash = MagicMock()
        mock_cash.__class__ = type("Cash", (), {})

        mock_option = MagicMock()
        mock_option.__class__ = type("VanillaOption", (), {})

        # Note: The actual function groups by type(trade), so this test
        # demonstrates the grouping behavior
        trades = [mock_cash, mock_option]
        result = trades_by_product(trades)

        # Each mock has a unique type, so we expect 2 groups
        assert len(result) == 2


class TestTradesByCcy:
    """Tests for trades_by_ccy function."""

    def test_empty_trades(self):
        result = trades_by_ccy([])
        assert len(result) == 0

    def test_groups_by_currency(self):
        # Create mock trades with delta_ccys method
        mock_btc_trade = MagicMock()
        mock_btc_trade.delta_ccys.return_value = ["BTC"]

        mock_eth_trade = MagicMock()
        mock_eth_trade.delta_ccys.return_value = ["ETH"]

        trades = [mock_btc_trade, mock_eth_trade]
        result = trades_by_ccy(trades)

        assert "BTC" in result
        assert "ETH" in result
        assert len(result["BTC"]) == 1
        assert len(result["ETH"]) == 1


# Integration-style tests that might need mocking of external dependencies

class TestSeparateExpiryPortfolio:
    """Tests for separate_expiry_portfolio function."""

    def test_separates_by_expiry(self):
        # Create mock portfolio with by_expiry method
        cutoff = datetime.datetime(2024, 1, 15)
        before_date = datetime.datetime(2024, 1, 10)
        after_date = datetime.datetime(2024, 1, 20)

        mock_before_trade = MagicMock()
        mock_after_trade = MagicMock()
        mock_no_expiry_trade = MagicMock()

        mock_portfolio = MagicMock()
        mock_portfolio.by_expiry.return_value = {
            before_date: MagicMock(trades=[mock_before_trade]),
            after_date: MagicMock(trades=[mock_after_trade]),
            "no_expiry": MagicMock(trades=[mock_no_expiry_trade]),
        }

        before_pf, after_pf = separate_expiry_portfolio(mock_portfolio, cutoff)

        # Before portfolio should have trades expiring before cutoff
        assert mock_before_trade in before_pf.trades
        # After portfolio should have trades expiring after cutoff and no_expiry
        assert mock_after_trade in after_pf.trades
        assert mock_no_expiry_trade in after_pf.trades


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
