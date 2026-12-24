from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import projects
from ui import analysis, common

ROOT = Path(__file__).resolve().parent.parent
PROJECT_PAGES = ("workspace", "dashboard", "agents", "health", "drafts", "chat")


def start(workspace=None):
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    if workspace:
        app.query_params["workspace"] = workspace
    return app


def open_page(app, name):
    app._page_hash = common.PAGES[name]._script_hash
    return app.run()


@pytest.mark.parametrize("name", [*PROJECT_PAGES, "settings", "guide"])
def test_pages_with_and_without_a_project(name):
    app = start().run()
    assert not app.exception
    open_page(app, name)
    assert not app.exception
    if name in PROJECT_PAGES:
        assert app.title[0].value == "Open a project first"
    workspace = projects.new_workspace()
    projects.add_sample(workspace, "Clinic Booking Portal")
    app = open_page(start(workspace).run(), name)
    assert not app.exception and app.title[0].value != "Open a project first"


def test_switching_projects_and_keeping_the_address():
    workspace = projects.new_workspace()
    first, second = (projects.create(workspace, name) for name in ("First", "Second"))
    app = start(workspace).run()
    assert app.session_state.project == second["id"]
    app.selectbox(key="picker").select(first["id"]).run()
    assert app.session_state.project == first["id"] and app.query_params["workspace"] == workspace


def test_a_visitor_key_is_not_shared_or_written(tmp_path):
    app = open_page(start().run(), "settings")
    app.text_input[0].input("secret-key-123")
    next(button for button in app.button if button.label == "Use this key").click().run()
    assert not app.exception and app.session_state.ai["key"] == "secret-key-123"
    assert "ai" not in open_page(start().run(), "settings").session_state
    assert not any(b"secret-key-123" in path.read_bytes() for path in tmp_path.rglob("*") if path.is_file())


def test_document_text_cannot_add_markup():
    item = {"evidence": "<script>alert(1)</script>", "source": "<b>", "verified": True}
    html = common._row("g", "<img src=x onerror=alert(1)>", ["<i>"], item, None)
    assert "<script" not in html and "<img" not in html and "<i>" not in html


def test_draft_download():
    item = {"risk": "Late delivery", "impact": None, "mitigation": None, "owner": None,
            "verified": True, "source": "plan.txt", "evidence": "It is late"}
    text = analysis.draft_markdown("Demo", "risk_register", [item])
    assert "## 1. Late delivery" in text and "- Owner: Unassigned" in text and "“It is late”" in text
    assert "No items were generated" in analysis.draft_markdown("Demo", "user_stories", [])
