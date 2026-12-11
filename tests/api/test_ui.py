"""The single-page UI: served from the package, locked down by CSP, and wired to the real API."""

import re
from pathlib import Path

from fakenews.api.app import STATIC_DIR
from tests.api.test_app import make_client


def test_index_is_served_with_security_headers() -> None:
    with make_client() as client:
        r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "<title>Fake news headline classifier</title>" in r.text


def test_index_answers_head() -> None:
    with make_client() as client:
        assert client.head("/").status_code == 200


def test_static_assets_are_served() -> None:
    with make_client() as client:
        js = client.get("/static/app.js")
        css = client.get("/static/style.css")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"]
    assert css.status_code == 200
    assert css.headers["content-type"].startswith("text/css")


def test_ui_is_not_in_the_openapi_schema() -> None:
    with make_client() as client:
        paths = client.get("/openapi.json").json()["paths"]
    assert "/" not in paths


def test_page_has_no_inline_code() -> None:
    """The CSP blocks inline scripts, styles and handlers, so the page must not use any."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<script(?![^>]*\bsrc=)", html)
    assert "<style" not in html
    assert not re.search(r"\son[a-z]+=", html)
    assert " style=" not in html


def test_page_assets_exist() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    for ref in re.findall(r'(?:src|href)="/static/([^"]+)"', html):
        assert (STATIC_DIR / ref).is_file(), ref


def test_ui_only_calls_endpoints_the_api_has() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    called = set(re.findall(r'api\("(/[a-z/]*)"', js))
    assert called == {"/health", "/metadata", "/predict", "/feedback"}
    with make_client() as client:
        paths = set(client.get("/openapi.json").json()["paths"])
    assert called <= paths


def test_ui_never_writes_html_from_data() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js
    assert "insertAdjacentHTML" not in js


def test_metadata_reports_feedback_availability(tmp_path: Path) -> None:
    with make_client() as client:
        assert client.get("/metadata").json()["feedback_enabled"] is False
    with make_client(prediction_db=str(tmp_path / "log.db")) as client:
        assert client.get("/metadata").json()["feedback_enabled"] is True
