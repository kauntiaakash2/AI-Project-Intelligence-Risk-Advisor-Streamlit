import io
import json
import time
import zipfile

import httpx
import pytest

import jobs
import projects
from app.agents.llm import AgentError
from app.ingestion.parsers import IngestionError
from app.insights import dashboard
from app.rag.pipeline import KnowledgeBase


@pytest.fixture
def workspace():
    return projects.new_workspace()


@pytest.fixture
def project(workspace):
    return projects.create(workspace, "  Demo   project ", "About it")


def names(project):
    return [document["filename"] for document in KnowledgeBase(project["id"]).documents()]


def stored(project):
    return list((projects._folder(project["id"]) / "files").glob("*"))


def test_create_rename_and_list(workspace, project):
    assert project["name"] == "Demo project"
    projects.rename(project["id"], "New name", "")
    assert [item["name"] for item in projects.list_projects(workspace)] == ["New name"]
    with pytest.raises(ValueError):
        projects.rename(project["id"], "   ", "")


def test_workspaces_and_projects_are_separate(workspace, project):
    other = projects.create(workspace, "Other")
    projects.add_file(project["id"], "a.txt", b"The launch is on Friday.")
    assert names(project) == ["a.txt"] and names(other) == []
    assert projects.list_projects(projects.new_workspace()) == []
    for bad in ("", "*", "../x", None, "A" * 24):
        assert not projects.valid_workspace(bad) and projects.list_projects(bad) == []
    with pytest.raises(ValueError):
        projects.delete("../../etc")


def test_saving_the_same_name_replaces_the_file(project):
    projects.add_file(project["id"], "note.md", b"Old plan")
    projects.add_file(project["id"], "note.md", b"New plan")
    assert names(project) == ["note.md"]
    assert [path.read_bytes() for path in stored(project)] == [b"New plan"]
    document = KnowledgeBase(project["id"]).documents()[0]
    projects.remove_file(project["id"], document["doc_id"])
    assert names(project) == [] and stored(project) == []


def test_bad_files_leave_nothing_behind(project, monkeypatch):
    for name, data in (("run.exe", b"x"), ("empty.txt", b""), ("broken.pdf", b"not a pdf")):
        with pytest.raises(IngestionError):
            projects.add_file(project["id"], name, data)
    monkeypatch.setenv("MAX_UPLOAD_MB", "0")
    with pytest.raises(IngestionError):
        projects.add_file(project["id"], "big.txt", b"too big")
    assert stored(project) == []
    assert projects.clean_filename("../../etc/no\nte.txt") == "note.txt"


def test_delete_removes_everything(workspace):
    project = projects.add_sample(workspace, "Campus Event Manager")
    folders = projects._folder(project["id"]), projects.snapshot_path(project["id"]).parent
    assert all(folder.exists() for folder in folders)
    projects.delete(project["id"])
    assert not any(folder.exists() for folder in folders)
    assert projects.list_projects(workspace) == [] and names(project) == []


@pytest.mark.parametrize("name", projects.SAMPLE_PROJECTS)
def test_samples_open_with_current_results(workspace, name):
    data = dashboard(KnowledgeBase(projects.add_sample(workspace, name)["id"]))
    assert data["document_count"] == 4 and not data["stale"]
    assert data["health"]["score"] is not None and data["timestamp"].startswith("2026-12-22")


def test_backup_round_trip(workspace):
    project = projects.add_sample(workspace, "Campus Event Manager")
    projects.add_file(project["id"], "extra.md", b"A later update about the launch.")
    stale = projects.import_backup(workspace, projects.export_backup(project))
    assert projects.saved_results(stale["id"]) == {}            # outdated results are not backed up

    original = projects.add_sample(workspace, "Campus Event Manager")
    copy = projects.import_backup(projects.new_workspace(), projects.export_backup(original))
    assert copy["id"] != original["id"] and names(copy) == names(original)
    before, after = (dashboard(KnowledgeBase(item["id"])) for item in (original, copy))
    assert before["analysis"] == after["analysis"] and before["timestamp"] == after["timestamp"]
    assert not after["stale"]


def archive(manifest, files=()):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as file:
        file.writestr("project.json", json.dumps(manifest))
        for name, content in files:
            file.writestr(name, content)
    return buffer.getvalue()


def test_bad_backups_are_refused(workspace, monkeypatch):
    listed = {"name": "x", "files": [{"path": "files/a", "filename": "a.exe"}]}
    bad = [b"not a zip", archive({}), archive([]), archive({"name": "x", "files": [{"path": "gone", "filename": "a.txt"}]}),
           archive(listed, [("files/a", "hello")]),
           archive({"name": "x", "files": [], "results": {"timestamp": "now", "model": "m", "analysis": {}}}),
           archive({"name": "x", "files": [], "results": {"timestamp": "2026-01-01", "model": "m", "analysis": {"other": {}}}}),
           archive({"name": "x", "files": [], "drafts": {"user_stories": "text"}})]
    for data in bad:
        with pytest.raises(ValueError):
            projects.import_backup(workspace, data)
    monkeypatch.setattr(projects, "BACKUP_MAX_BYTES", 10)
    with pytest.raises(ValueError, match="too large"):
        projects.import_backup(workspace, archive({"name": "x", "files": []}))
    assert projects.list_projects(workspace) == []


class FakeLLM:
    model = "fake"

    def __init__(self, fail_on=None):
        self.fail_on, self.calls = fail_on, 0

    def generate(self, system, prompt):
        self.calls += 1
        if self.fail_on == self.calls:
            raise AgentError("Limit reached.")
        quote = {"evidence": "Ship the beta by Friday", "source": "plan.txt"}
        return json.dumps({"goals": [{"description": "Ship the beta", **quote}], "risks": [{"description": "Late", **quote}],
                           "blockers": [], "action_items": [], "pending_decisions": [],
                           "user_stories": [{"story": "As a user, I want a beta", **quote}], "not_found": []})


def finish(project):
    for _ in range(200):
        if not jobs.running(project["id"]):
            return jobs.current(project["id"])
        time.sleep(.02)
    raise AssertionError("The run did not finish.")


def test_failed_run_keeps_finished_agents_and_continues(project):
    projects.add_file(project["id"], "plan.txt", b"Goal: Ship the beta by Friday, 5 March 2027.")
    assert jobs.start_analysis(project["id"], FakeLLM(fail_on=2))
    job = finish(project)
    assert job.state == "failed" and job.error == "Limit reached."
    assert set(projects.saved_results(project["id"])["analysis"]) == {"scope"}
    assert dashboard(KnowledgeBase(project["id"]))["analysis"] is None

    llm = FakeLLM()
    jobs.start_analysis(project["id"], llm)
    assert finish(project).state == "done" and llm.calls == 2
    data = dashboard(KnowledgeBase(project["id"]))
    assert data["analysis"]["scope"]["goals"][0]["verified"] and not data["stale"]

    projects.add_file(project["id"], "later.txt", b"A later update.")
    assert dashboard(KnowledgeBase(project["id"]))["stale"]
    jobs.start_analysis(project["id"], FakeLLM(), "scope")      # changed files start a new set of results
    finish(project)
    assert set(projects.saved_results(project["id"])["analysis"]) == {"scope"}


def test_only_one_run_at_a_time_and_drafts(project):
    projects.add_file(project["id"], "plan.txt", b"Goal: Ship the beta by Friday, 5 March 2027.")

    class Slow(FakeLLM):
        def generate(self, system, prompt):
            time.sleep(.3)
            return super().generate(system, prompt)

    assert jobs.start_drafts(project["id"], Slow())
    assert not jobs.start_analysis(project["id"], FakeLLM())
    jobs.clear(project["id"])
    assert finish(project).state == "done"                      # clear leaves a running job alone
    assert projects.saved_drafts(project["id"])["drafts"]["user_stories"][0]["verified"]


def test_real_search_model_finds_meaning(monkeypatch, project):
    """Downloads the model once (about 80 MB). The other tests use a simple offline stand-in."""
    monkeypatch.setenv("EMBEDDING_BACKEND", "onnx")
    try:
        projects.add_file(project["id"], "a.txt", b"Nobody has been assigned to the payment work.")
    except (OSError, httpx.HTTPError):
        pytest.skip("The search model could not be downloaded.")
    projects.add_file(project["id"], "b.txt", b"The office plants are watered on Mondays.")
    assert KnowledgeBase(project["id"]).retrieve("tasks without an owner", 1)[0]["metadata"]["filename"] == "a.txt"
