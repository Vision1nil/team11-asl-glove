import tomllib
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
