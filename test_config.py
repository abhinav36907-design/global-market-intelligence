"""Configuration integrity tests."""

from pathlib import Path

import yaml


CONFIG_PATH = Path(__file__).resolve().parent / "config" / "config.yaml"


def load_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def test_project_configuration_has_expected_sections():
    config = load_config()
    assert config["project"]["name"]
    assert config["project"]["reporting_currency"] == "USD"
    assert config["market_regime"]["clusters"] == 2
    assert config["volatility"]["forecast_horizon"] == 21


def test_configured_asset_universe_contains_14_unique_assets():
    config = load_config()
    assets = (
        config["assets"]["us_stocks"]
        + config["assets"]["international_stocks"]
        + config["assets"]["equity_etfs"]
        + config["assets"]["gold_etfs"]
    )
    assert len(assets) == 14
    assert len(set(assets)) == 14
