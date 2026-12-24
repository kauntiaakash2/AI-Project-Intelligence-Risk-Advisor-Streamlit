"""The pages for managing projects: Projects, Workspace, AI settings and Guide."""
from __future__ import annotations

import csv
import io
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

import jobs
import projects
from app.config import SUPPORTED_EXTENSIONS, get_settings
from app.ingestion.parsers import IngestionError, _decode, _parse_rows
from app.insights import dashboard as load_dashboard
from app.rag.pipeline import KnowledgeBase
from ui.common import (PAGES, PROVIDERS, ai_settings, current_project, open_project, open_workspace,
                       page_header, plain, show_run, when, workspace)

ROOT = Path(__file__).resolve().parent.parent
TASK_COLUMNS = ["ID", "Task", "Owner", "Due", "Status", "Workstream"]
STATUSES = ["Not Started", "In Progress", "Blocked", "Done"]


def _flash(message: str) -> None:
    """Show a message after the page has been redrawn."""
    st.session_state.flash = message


def show_flash() -> None:
    if message := st.session_state.pop("flash", None):
        st.toast(message, icon=":material/check_circle:")


# ----- Projects -----
@st.dialog("New project")
def _new_project() -> None:
    with st.form("new_project", border=False):
        name = st.text_input("Name", max_chars=projects.MAX_NAME)
        description = st.text_area("Description (optional)", max_chars=projects.MAX_DESCRIPTION, height=90,
                                   help="For your own reference. The agents read only the project's files.")
        if st.form_submit_button("Create project", type="primary"):
            try:
                open_project(projects.create(workspace(), name, description)["id"])
            except ValueError as exc:
                st.error(str(exc))
                return
            _flash("Project created. Now add some files.")
            st.switch_page(PAGES["workspace"])


@st.dialog("Restore a backup")
def _restore() -> None:
    st.caption("Choose a ZIP downloaded from a project's Details tab. It opens as a new project.")
    upload = st.file_uploader("Project backup", type="zip", max_upload_size=100)
    if upload and st.button("Restore project", type="primary"):
        try:
            with st.spinner("Restoring files…"):
                open_project(projects.import_backup(workspace(), upload.getvalue())["id"])
        except ValueError as exc:
            st.error(str(exc))
            return
        _flash("Project restored.")
        st.switch_page(PAGES["dashboard"])


def _samples() -> None:
    st.caption("Sample projects open with results saved from a real run, so no key is needed to look around.")
    with st.container(horizontal=True):
        for name in projects.SAMPLE_PROJECTS:
            if st.button(f"Try {name}", icon=":material/science:"):
                with st.spinner("Preparing the sample. The first time also downloads the search model…"):
                    open_project(projects.add_sample(workspace(), name)["id"])
                st.switch_page(PAGES["dashboard"])


def home() -> None:
    st.title("Spot delivery risks before deadlines slip.", anchor=False)
    st.markdown("Turn project files into a clear picture of scope, delivery risks and what needs attention next.")
    with st.container(horizontal=True):
        if st.button("New project", type="primary", icon=":material/add:"):
            _new_project()
        if st.button("Restore a backup", icon=":material/upload:"):
            _restore()
    items = projects.list_projects(workspace())
    current = current_project()
    if items:
        st.subheader("Your projects", anchor=False)
    for start in range(0, len(items), 3):
        for column, project in zip(st.columns(3), items[start:start + 3]):
            data = load_dashboard(KnowledgeBase(project["id"]))
            with column.container(border=True, height="stretch"):
                st.text(project["name"])
                if project["description"]:
                    st.caption(plain(project["description"]))
                score = data["health"] and data["health"]["score"]
                st.caption(f"{data['document_count']} file{'' if data['document_count'] == 1 else 's'} · " + ("Not analysed yet" if not data["analysis"] else
                           "No score yet" if score is None else f"Health {score}/100")
                           + (" · Outdated" if data["stale"] else "") + (" · Open now" if project["id"] == current["id"] else ""))
                if st.button("Open", key=f"open_{project['id']}", width="stretch"):
                    open_project(project["id"])
                    st.switch_page(PAGES["dashboard" if data["analysis"] else "workspace"])
    st.subheader("Try a sample" if items else "New here? Try a sample", anchor=False)
    _samples()
    with st.expander("Come back later or share your projects", icon=":material/link:"):
        st.markdown("Bookmark this page's address to return to these projects. **Anyone with the address or this code can "
                    "open, change and delete them**, so share it only with people you trust.")
        st.code(workspace(), language=None)
        with st.form("open_code", border=False):
            code = st.text_input("Open another workspace", placeholder="Paste a workspace code").strip()
            if st.form_submit_button("Open workspace"):
                if projects.valid_workspace(code):
                    open_workspace(code)
                    st.rerun()
                st.error("That code is not valid. It has 24 letters and numbers.")
        st.caption("Free hosting can erase saved files when the app restarts. Download a backup of anything you want to keep.")


# ----- Workspace: files -----
def _upload(project_id: str) -> None:
    round_ = st.session_state.setdefault("upload_round", 0)
    limit = get_settings().max_upload_mb
    with st.form("upload", border=True):
        files = st.file_uploader("Add files", type=[ext[1:] for ext in sorted(SUPPORTED_EXTENSIONS)], accept_multiple_files=True,
                                 key=f"files_{round_}", max_upload_size=limit,
                                 help="A file with the same name replaces the older version.")
        if not st.form_submit_button("Add to project", type="primary", icon=":material/upload_file:"):
            return
    if not files:
        st.info("Choose at least one file first.")
        return
    batch, added, problems = str(uuid.uuid4()), 0, []
    progress = st.progress(0.0)
    for number, file in enumerate(files, start=1):
        progress.progress((number - 1) / len(files), text=f"Reading file {number} of {len(files)}…")
        try:
            result = projects.add_file(project_id, file.name, file.getvalue(), batch)
            added += 1
            problems += [f"{file.name}: {warning}" for warning in result.warnings]
        except IngestionError as exc:
            problems.append(f"{file.name}: {exc}")
    progress.empty()
    st.session_state.upload_round += 1
    st.session_state.upload_notes = problems
    if added:
        _flash(f"{added} file{'' if added == 1 else 's'} added.")
    st.rerun()


def _edit(document: dict | None, kind: str = "note") -> None:
    """Open the Write tab on a saved file, or on an empty note or task list."""
    st.session_state.editor = {"id": uuid.uuid4().hex, "document": document, "kind": kind}
    st.session_state.workspace_tab = "Write"


def _files(project: dict, documents: list[dict]) -> None:
    _upload(project["id"])
    for note in st.session_state.pop("upload_notes", []):
        st.warning("Check this file:", icon=":material/warning:")
        st.text(note)
    if not documents:
        st.caption("No files yet. Upload some above, or open the Write tab to create one here.")
        return
    labels = {"initial": "First upload", "added": "Added later", "updated": "New version"}
    for document in documents:
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            with st.container(gap="xxsmall"):
                st.text(document["filename"])
                st.caption(f"{labels.get(document['upload_kind'], 'Added')} · {document['chunks']} searchable section{'' if document['chunks'] == 1 else 's'}"
                           + (f" · {when(document['uploaded_at'])}" if document["uploaded_at"] else ""))
            key = document["doc_id"]
            st.button("Edit", key=f"edit_{key}", icon=":material/edit:", on_click=_edit,
                      args=(document, "table" if document["source_type"] == "csv" else "note"))
            path = projects.file_path(project["id"], document)
            if path.exists():
                st.download_button("Download", path.read_bytes(), document["filename"], key=f"get_{key}",
                                   icon=":material/download:", on_click="ignore")
            with st.popover("Remove", icon=":material/delete:"):
                st.markdown("Remove this file from the project?")
                if st.button("Remove file", key=f"remove_{key}", type="primary"):
                    projects.remove_file(project["id"], key)
                    _flash("File removed.")
                    st.rerun()


# ----- Workspace: write -----
def _table(project_id: str, document: dict | None) -> pd.DataFrame:
    if document is None:
        return pd.DataFrame([[None] * len(TASK_COLUMNS)] * 3, columns=TASK_COLUMNS, dtype=object)
    rows, _ = _parse_rows(_decode(projects.file_path(project_id, document).read_bytes()))
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    width = max(map(len, rows))
    header: list[str] = []
    for number, name in enumerate(rows[0] + [""] * (width - len(rows[0])), start=1):
        name = name.strip() or f"Column {number}"
        header.append(name if name not in header else f"{name} {number}")
    return pd.DataFrame([row + [""] * (width - len(row)) for row in rows[1:]], columns=header, dtype=str)


def _write(project: dict, documents: list[dict]) -> None:
    editor = st.session_state.get("editor")
    if not editor or (editor["document"] and editor["document"] not in documents):
        with st.container(border=True):
            st.markdown("Write project information here instead of uploading it. You can change it at any time.")
            with st.container(horizontal=True):
                st.button("Write a note", type="primary", icon=":material/edit_note:", on_click=_edit, args=(None, "note"))
                st.button("Make a task list", icon=":material/table:", on_click=_edit, args=(None, "table"))
            st.caption("To change a file you already added, select Edit beside it in the Files tab.")
        return

    document, kind, key = editor["document"], editor["kind"], editor["id"]
    original = document["filename"] if document else ""
    text_file = document is None or document["source_type"] in {"txt", "csv"}
    if not text_file:
        st.info("Word and PDF files are edited as plain text. Saving replaces the original with a .md file, without its layout.",
                icon=":material/info:")
    suffix = ".csv" if kind == "table" else (Path(original).suffix if document and text_file else ".md")
    title = st.text_input("File name", Path(original).stem if document else "", key=f"title_{key}", max_chars=100,
                          placeholder="Weekly status update" if kind == "note" else "Project tasks")
    if kind == "table":
        table = _table(project["id"], document)
        config = {name: st.column_config.TextColumn(name) for name in table.columns}
        if document is None:
            config["Status"] = st.column_config.SelectboxColumn("Status", options=STATUSES)
            config["Due"] = st.column_config.TextColumn("Due", help="Use YYYY-MM-DD, such as 2027-03-15.")
        edited = st.data_editor(table, num_rows="dynamic", hide_index=True, key=f"table_{key}", column_config=config,
                                width="stretch", height=380, placeholder="")
        st.caption("Add a row at the bottom. Leave Owner empty if nobody has the task: the app reports it.")
        rows = [[str(cell).strip() if pd.notna(cell) else "" for cell in row] for row in edited.itertuples(index=False)]
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator="\n").writerows([list(edited.columns), *(row for row in rows if any(row))])
        content = buffer.getvalue()
    else:
        start = ""
        if document:
            path = projects.file_path(project["id"], document)
            start = _decode(path.read_bytes()) if text_file else projects.file_text(project["id"], document)
        content = st.text_area("Text", start, key=f"text_{key}", height=420,
                               placeholder="Goals, decisions, risks, meeting notes…")

    with st.container(horizontal=True):
        save = st.button("Save to project", type="primary", icon=":material/save:")
        if st.button("Close without saving"):
            del st.session_state.editor
            st.session_state.next_tab = "Files"
            st.rerun()
    if not save:
        return
    name = " ".join(title.split())
    taken = {item["filename"].lower() for item in documents} - {original.lower()}
    if not name or not content.strip():
        st.error("Add a file name and some content before saving.")
    elif (name + suffix).lower() in taken:
        st.error("Another file in this project already has that name. Choose a different one.")
    else:
        try:
            with st.spinner("Saving…"):
                result = projects.add_file(project["id"], name + suffix, content.encode("utf-8"))
                if document and result.filename != original and result.doc_id != document["doc_id"]:
                    projects.remove_file(project["id"], document["doc_id"])
        except IngestionError as exc:
            st.error(str(exc))
            return
        del st.session_state.editor
        st.session_state.next_tab = "Files"
        _flash("Saved. Run the agents again to include this change.")
        st.rerun()


# ----- Workspace: test and details -----
def _test(project: dict, documents: list[dict]) -> None:
    st.markdown("Check what the app finds in your files before running the agents. This needs no AI key.")
    with st.form("search", border=False):
        query = st.text_input("Search your files", placeholder="Which tasks have no owner?")
        count = st.slider("Number of results", 1, 10, 5)
        st.form_submit_button("Search", type="primary", icon=":material/search:", disabled=not documents)
    if not query.strip() or not documents:
        return
    for hit in KnowledgeBase(project["id"]).retrieve(query, count):
        with st.container(border=True):
            page = hit["metadata"].get("page_start")
            st.caption(f"{max(0, hit['score']):.0%} match" + (f" · page {page}" if page else ""))
            st.text(hit["metadata"]["filename"])
            st.text(hit["text"])


def _details(project: dict) -> None:
    with st.form("details"):
        name = st.text_input("Name", project["name"], max_chars=projects.MAX_NAME)
        description = st.text_area("Description", project["description"], max_chars=projects.MAX_DESCRIPTION, height=90)
        if st.form_submit_button("Save details", type="primary"):
            try:
                projects.rename(project["id"], name, description)
            except ValueError as exc:
                st.error(str(exc))
            else:
                _flash("Details saved.")
                st.rerun()
    with st.container(border=True):
        st.markdown("**Backup**")
        st.caption("A ZIP with the project's files and its current results. Restore it from the Projects page.")
        st.download_button("Download backup", lambda: projects.export_backup(project), "project-backup.zip", "application/zip",
                           icon=":material/download:", on_click="ignore")
    with st.container(border=True):
        st.markdown("**Delete project**")
        st.caption("Deletes its files and results. This cannot be undone.")
        busy = jobs.running(project["id"])
        with st.popover("Delete project", icon=":material/delete:", disabled=busy):
            st.markdown("Delete this project and everything in it?")
            if st.button("Delete it", type="primary"):
                projects.delete(project["id"])
                st.session_state.pop("project", None)
                _flash("Project deleted.")
                st.switch_page(PAGES["home"])
        if busy:
            st.caption("Wait for the current run to finish first.")


def workspace_page() -> None:
    project = current_project()
    page_header("Workspace", "Upload files, write your own, test the search and change the project whenever you like.")
    show_run(project["id"])
    if tab := st.session_state.pop("next_tab", None):
        st.session_state.workspace_tab = tab
    st.session_state.setdefault("workspace_tab", "Files")
    st.session_state.workspace_tab = st.session_state.workspace_tab       # keeps the choice when leaving the page
    documents = KnowledgeBase(project["id"]).documents()
    tab = st.segmented_control("Section", ["Files", "Write", "Test", "Details"], key="workspace_tab", required=True,
                               label_visibility="collapsed")
    if tab == "Write":
        _write(project, documents)
    elif tab == "Test":
        _test(project, documents)
    elif tab == "Details":
        _details(project)
    else:
        _files(project, documents)


# ----- AI settings -----
def settings() -> None:
    page_header("AI settings", "Choose which AI service reads your files.")
    own = st.session_state.get("ai")
    active = ai_settings()
    if active["key"]:
        whose = "your own key" if own else "the key provided with this app"
        st.success(f"Ready. Using {PROVIDERS[active['provider']][0]} ({active['model']}) with {whose}.", icon=":material/check_circle:")
    else:
        st.info("No key yet. Sample results, search and editing all work without one.", icon=":material/key:")
    provider = st.segmented_control("Provider", list(PROVIDERS), default=active["provider"], required=True,
                                    format_func=lambda name: PROVIDERS[name][0])
    label, _, link = PROVIDERS[provider]
    default = active["model"] if active["provider"] == provider else getattr(get_settings(), f"{provider}_model")
    with st.form(f"ai_{provider}"):
        key = st.text_input(f"{label} API key", type="password", autocomplete="off",
                            placeholder="Saved for this visit" if own and own["provider"] == provider else "")
        model = st.text_input("Model", default, help="Leave this as it is unless you know you need another model.")
        st.caption(f"[Create a {label} key]({link}). It stays in memory for this visit only and is never saved to disk.")
        if st.form_submit_button("Use this key", type="primary"):
            key = key.strip() or (own["key"] if own and own["provider"] == provider else "")
            if key and key.isascii() and key.isprintable() and model.strip():
                st.session_state.ai = {"provider": provider, "key": key, "model": model.strip()}
                _flash("AI settings updated.")
                st.rerun()
            st.error("Paste a valid key and model name first.")
    if own and st.button("Forget my key", icon=":material/key_off:"):
        del st.session_state.ai
        _flash("Your key was removed.")
        st.rerun()
    st.caption("When you run the agents, write drafts or chat, parts of your files are sent to the chosen provider. "
               "Check its data terms before using confidential files.")


# ----- Guide -----
STEPS = (
    ("Create a project", "Use one project per piece of work. Switch between them from the sidebar at any time."),
    ("Add information", "Upload PDF, Word, CSV, text or Markdown files, or write notes and task lists in Workspace."),
    ("Test it", "Use the Test tab to check that the app finds the right passages. It needs no AI key."),
    ("Run the agents", "Three agents look for scope, risks and blockers. Open a finding to see the quote behind it."),
    ("Change and repeat", "Edit, replace or remove files, then run the agents again. Results are marked outdated until you do."),
)
QUESTIONS = (
    ("What does verified mean?", "The quoted text was found word for word in your files. It proves the quote exists, not that "
     "the AI understood it correctly, so read it in context."),
    ("How is the health score worked out?", "It is the average of three areas. Scope gives 25 points for each of goals, "
     "milestones, deliverables and responsibilities. Timeline and blockers give up to 70 points for open tasks that are not "
     "overdue or blocked, and up to 30 that go down with each extra risk or blocker found in your notes. It is a guide, not a prediction."),
    ("Where do my files go?", "They are stored on the server running this app. Relevant passages go to your chosen AI provider "
     "when you run the agents, write drafts or chat."),
    ("Who can see my projects?", "Anyone with your workspace address or code, and whoever runs this app. Other visitors get "
     "their own separate workspace."),
    ("Will my projects still be here tomorrow?", "Free hosting can erase files when the app restarts. Download a backup from "
     "Workspace, then restore it from the Projects page."),
    ("Which columns should a task list have?", "Task, Owner, Due and Status are enough. Add Workstream to group tasks in the "
     "heat map. Dates work best as YYYY-MM-DD."),
)


def guide() -> None:
    page_header("Guide", "How to go from a folder of files to a clear list of risks and actions.")
    for number, (title, text) in enumerate(STEPS, start=1):
        with st.container(border=True):
            st.markdown(f"**{number}. {title}**")
            st.caption(text)
    st.subheader("Questions", anchor=False)
    for question, answer in QUESTIONS:
        with st.expander(question):
            st.markdown(answer)
    st.subheader("Meet the developer", anchor=False)
    with st.container(border=True):
        photo, text = st.columns([1, 4], vertical_alignment="center")
        photo.image(ROOT / "assets" / "akash.jpg", width=140)
        with text:
            st.markdown("**Akash Agarwal**")
            st.markdown("I built Project Intelligence to help teams check what changed between the project plan and the latest update.")
            st.link_button("Visit my website", "https://kauntiaakash2.tech/", icon=":material/open_in_new:")
