import tomllib
from os import X_OK, access
from pathlib import Path

import asl_glove
from asl_glove.web import DEFAULT_STATIC_ROOT


def test_dashboard_assets_live_inside_the_installable_package() -> None:
    package_root = Path(asl_glove.__file__).parent

    assert DEFAULT_STATIC_ROOT.parent == package_root
    assert (DEFAULT_STATIC_ROOT / "index.html").is_file()
    assert (DEFAULT_STATIC_ROOT / "styles.css").is_file()
    assert (DEFAULT_STATIC_ROOT / "app.js").is_file()
    for asset in (
        "train.html",
        "train.js",
        "predict.html",
        "predict.js",
        "workflow.js",
    ):
        assert (DEFAULT_STATIC_ROOT / asset).is_file()


def test_setuptools_includes_dashboard_package_data() -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert "static/*" in project["tool"]["setuptools"]["package-data"]["asl_glove"]


def test_required_operational_artifacts_are_present() -> None:
    service_unit = Path("deploy/systemd/asl-glove-dashboard.service")
    installer = Path("scripts/install_dashboard_service.sh")

    assert service_unit.is_file()
    assert installer.is_file()
    assert access(installer, X_OK)
