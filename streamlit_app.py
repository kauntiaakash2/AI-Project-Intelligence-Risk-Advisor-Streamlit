"""AI Project Intelligence & Risk Advisor. Run: streamlit run streamlit_app.py"""
import os
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config("Project Intelligence", str(ROOT / "assets" / "logo.png"), layout="wide")

# Settings are read from environment variables, so pass on the ones saved as Streamlit secrets.
SECRETS = ("LLM_PROVIDER", "GROQ_API_KEY", "GROQ_MODEL", "GEMINI_API_KEY", "GEMINI_MODEL", "INSIGHTS_AGENT_PAUSE_SECONDS",
           "AGENT_K_PER_QUERY", "ASSISTANT_K", "AGENT_MAX_CONTEXT_WORDS", "AGENT_MAX_BATCHES", "MAX_UPLOAD_MB")
try:
    for name in SECRETS:
        if str(st.secrets.get(name, "")).strip():
            os.environ[name] = str(st.secrets[name])
except FileNotFoundError:
    pass                                                    # no secrets file: visitors bring their own key
os.environ.setdefault("CHROMA_PATH", str(ROOT / "data" / "chroma"))
os.environ.setdefault("UPLOAD_DIR", str(ROOT / "data" / "projects"))

import projects  # noqa: E402
from ui import analysis, common, manage  # noqa: E402


def with_project(page):
    """Pages about a project need one to be open."""
    def show() -> None:
        if common.current_project():
            page()
            return
        st.title("Open a project first", anchor=False)
        st.markdown("Create a project, or try a sample, to use this page.")
        st.page_link(common.PAGES["home"], label="Go to Projects", icon=":material/folder_open:")
    return show


common.PAGES.update({
    "home": st.Page(manage.home, title="Projects", icon=":material/folder_open:", url_path="projects", default=True),
    "workspace": st.Page(with_project(manage.workspace_page), title="Workspace", icon=":material/edit_document:", url_path="workspace"),
    "dashboard": st.Page(with_project(analysis.dashboard), title="Dashboard", icon=":material/dashboard:", url_path="dashboard"),
    "agents": st.Page(with_project(analysis.agents), title="Agents", icon=":material/smart_toy:", url_path="agents"),
    "health": st.Page(with_project(analysis.health), title="Health", icon=":material/monitor_heart:", url_path="health"),
    "drafts": st.Page(with_project(analysis.drafts), title="Drafts", icon=":material/description:", url_path="drafts"),
    "chat": st.Page(with_project(analysis.chat), title="Chat", icon=":material/chat:", url_path="chat"),
    "settings": st.Page(manage.settings, title="AI settings", icon=":material/key:", url_path="settings"),
    "guide": st.Page(manage.guide, title="Guide", icon=":material/help:", url_path="guide"),
})
pages = common.PAGES
page = st.navigation({"": [pages["home"]],
                      "Project": [pages[name] for name in ("workspace", "dashboard", "agents", "health", "drafts", "chat")],
                      "App": [pages["settings"], pages["guide"]]})
st.html(common.STYLE)
st.logo(str(ROOT / "assets" / "logo.png"), size="large")
common.workspace()
current = common.current_project()


def switch() -> None:
    common.open_project(st.session_state.picker)
    st.session_state.pop("editor", None)


if current:
    names = {project["id"]: project["name"] for project in projects.list_projects(common.workspace())}
    st.session_state.picker = current["id"]
    st.sidebar.selectbox("Project", list(names), format_func=lambda key: names.get(key, "Project"), key="picker", on_change=switch)
manage.show_flash()
page.run()
