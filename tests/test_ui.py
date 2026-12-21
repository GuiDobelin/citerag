import json
import re
import shutil
import subprocess
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import get_args

import pytest
from fastapi.testclient import TestClient

from citerag.api import UI_DIR, QueryRequest, create_app, get_keyring, get_rag, get_settings
from citerag.auth import KeyRing
from citerag.models import RetrievalMode

JS_TESTS = Path(__file__).parent / "js"


@pytest.fixture
def ui_client(rag):
    app = create_app(ui=True)
    app.dependency_overrides[get_rag] = lambda: rag
    app.dependency_overrides[get_keyring] = lambda: KeyRing.parse("acme:" + "k" * 32)
    return TestClient(app)


class Refs(HTMLParser):
    """Collects inline scripts and styles, and the local files the page references."""

    def __init__(self) -> None:
        super().__init__()
        self.files: list[str] = []
        self.inline: list[str] = []
        self._tag: str | None = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self._tag = tag
        if any(name.startswith("on") for name in attrs):
            self.inline.append(f"<{tag}> event handler")
        if tag == "style" or "style" in attrs:
            self.inline.append(f"<{tag}> style")
        if tag == "script" and attrs.get("src"):
            self.files.append(attrs["src"])
        if tag == "link" and attrs.get("rel") == "stylesheet":
            self.files.append(attrs["href"])

    def handle_data(self, data):
        if self._tag == "script" and data.strip():
            self.inline.append("inline <script>")


def test_root_redirects_to_ui(ui_client):
    r = ui_client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/ui/"
    assert ui_client.get("/").url.path == "/ui/"
    assert ui_client.get("/ui").url.path == "/ui/"


def test_root_redirect_keeps_the_proxy_prefix(rag):
    client = TestClient(create_app(ui=True), root_path="/rag")
    assert client.get("/rag/", follow_redirects=False).headers["location"] == "/rag/ui/"
    # "/rag" first gets a trailing slash from Starlette, then the same redirect.
    for path in ("/", "/rag", "/rag/"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.url.path == "/rag/ui/", path
        assert all("/rag/" in h.headers["location"] for h in r.history), path


def test_page_and_assets_are_served_without_a_key(ui_client):
    page = ui_client.get("/ui/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")

    refs = Refs()
    refs.feed(page.text)
    assert sorted(refs.files) == ["app.js", "style.css"]
    types = {name: "text/javascript" for name in ("app.js", "api.js", "documents.js", "lib.js")}
    types["style.css"] = "text/css"
    for name, content_type in types.items():
        r = ui_client.get(f"/ui/{name}")
        assert r.status_code == 200, name
        assert r.headers["content-type"].startswith(content_type), name


def test_ui_is_locked_down_by_headers(ui_client):
    for path in ("/ui/", "/ui/app.js", "/ui/style.css"):
        headers = ui_client.get(path).headers
        csp = headers["content-security-policy"]
        assert "default-src 'none'" in csp and "script-src 'self'" in csp
        assert "unsafe-inline" not in csp and "frame-ancestors 'none'" in csp
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["cache-control"] == "no-cache"


def test_page_has_nothing_inline_that_the_csp_would_block(ui_client):
    # script-src/style-src 'self' would silently block inline code, breaking the page.
    refs = Refs()
    refs.feed(ui_client.get("/ui/").text)
    assert refs.inline == []


def test_every_element_the_scripts_look_up_is_on_the_page():
    # A renamed id would only fail in the browser, as a TypeError on null.
    page = (UI_DIR / "index.html").read_text()
    ids = set(re.findall(r'\bid="([^"]+)"', page))
    used = set()
    for script in UI_DIR.glob("*.js"):
        used |= set(re.findall(r'(?:\$|getElementById)\("([^"]+)"\)', script.read_text()))
    assert {"api-key", "conversation", "documents", "doc-list", "files"} <= used
    assert used - ids == set()


def test_query_options_match_the_api():
    # lib.js and the page check top_k and the mode before sending; keep them in line with the
    # API's own limits, or the UI would refuse values the API accepts (or the other way round).
    schema = QueryRequest.model_json_schema()["properties"]
    top_k = next(s for s in schema["top_k"]["anyOf"] if s.get("type") == "integer")
    lib = (UI_DIR / "lib.js").read_text()
    page = (UI_DIR / "index.html").read_text()
    assert f"export const MAX_TOP_K = {top_k['maximum']};" in lib
    assert f'id="top-k" type="number" min="{top_k["minimum"]}" max="{top_k["maximum"]}"' in page
    modes = set(get_args(RetrievalMode))
    in_lib = re.search(r"export const RETRIEVAL_MODES = (\[.*?\]);", lib).group(1)
    assert set(json.loads(in_lib)) == modes
    assert set(re.findall(r'<option value="([a-z]+)">', page)) == modes


def test_ui_does_not_open_the_api(ui_client):
    assert ui_client.post("/query/stream", json={"question": "x"}).status_code == 401
    assert ui_client.get("/documents").status_code == 401
    headers = {"Authorization": "Bearer " + "k" * 32}
    assert ui_client.get("/documents", headers=headers).status_code == 200


def test_unknown_ui_file_is_404(ui_client):
    assert ui_client.get("/ui/missing.js").status_code == 404
    # Encoded, so the client sends the dots instead of normalising them away.
    for path in ("/ui/%2e%2e/api.py", "/ui/..%2fapi.py", "/ui/%2e%2e%2fconfig.py"):
        r = ui_client.get(path)
        assert r.status_code == 404, path
        assert "def " not in r.text


def test_ui_can_be_disabled(rag):
    client = TestClient(create_app(ui=False))
    assert client.get("/ui/").status_code == 404
    assert client.get("/", follow_redirects=False).status_code == 404


def test_ui_setting_is_the_default(monkeypatch):
    get_settings.cache_clear()
    try:
        monkeypatch.setenv("CITERAG_UI", "false")
        assert TestClient(create_app()).get("/ui/").status_code == 404
        get_settings.cache_clear()
        monkeypatch.setenv("CITERAG_UI", "true")
        assert TestClient(create_app()).get("/ui/").status_code == 200
    finally:
        get_settings.cache_clear()


def test_ui_is_not_in_the_openapi_schema(ui_client):
    paths = ui_client.get("/openapi.json").json()["paths"]
    assert "/" not in paths and not any(p.startswith("/ui") for p in paths)


def test_ui_and_typing_files_are_in_the_wheel(tmp_path):
    from hatchling.builders.wheel import WheelBuilder

    root = Path(__file__).parents[1]
    [wheel] = WheelBuilder(str(root)).build(directory=str(tmp_path), versions=["standard"])
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        for path in UI_DIR.iterdir():
            assert f"citerag/ui/{path.name}" in names
        assert "citerag/py.typed" in names
        metadata_path = next(name for name in names if name.endswith(".dist-info/METADATA"))
        assert "Classifier: Typing :: Typed" in archive.read(metadata_path).decode().splitlines()


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_javascript_unit_tests():
    tests = sorted(str(p) for p in JS_TESTS.glob("*.test.mjs"))
    assert tests
    result = subprocess.run(["node", "--test", *tests], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
