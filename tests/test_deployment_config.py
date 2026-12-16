"""Static checks for the documented local Docker deployment."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_compose_initializes_database_before_starting_api():
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    assert {"db", "db-init", "api", "dashboard"}.issubset(services)
    assert services["db-init"]["depends_on"]["db"]["condition"] == "service_healthy"
    assert services["api"]["depends_on"]["db-init"]["condition"] == "service_completed_successfully"

    init_command = " ".join(services["db-init"]["command"])
    assert "api.database.init_db" in init_command
    assert "api.database.seed_assets" in init_command
    assert "api.database.load_market_data" in init_command


def test_dashboard_container_installs_historical_explorer_dependencies():
    requirements = (PROJECT_ROOT / "dashboard" / "requirements.txt").read_text(encoding="utf-8").lower()
    dockerfile = (PROJECT_ROOT / "dashboard" / "Dockerfile").read_text(encoding="utf-8")

    assert "scikit-learn" in requirements
    assert "dashboard/requirements.txt" in dockerfile
    assert "data/processed/" in dockerfile
