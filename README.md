# AI Project Intelligence & Risk Advisor

Turn project files into a clear picture of scope, delivery risks and what needs attention next. Every finding links back to a quote from your own documents.

![Dashboard with health scores, verified findings, top risks and actions](assets/screenshot.png)

## What it does

- **Many projects.** Create projects, switch between them from the sidebar, and back up or restore any of them.
- **Your information, your way.** Upload PDF, Word, CSV, text and Markdown files, or write notes and task lists in the app. Edit, replace or remove them at any time.
- **Test before you run.** Search your files to see which passages the app finds. This needs no AI key.
- **Three analysis agents.** They find scope and deliverables, delivery risks, and blockers and actions.
- **Checked evidence.** Code compares each quote with your files. Anything it cannot find is marked unconfirmed and left out of the score.
- **Project health score.** An explained score for scope clarity, timeline and blockers, with a heat map of open work.
- **Drafts and chat.** Generate user stories, a risk register and an action list, or ask questions and get answers with their sources.
- **Sample projects.** Two samples open with results saved from a real run on 22 December 2026 with `openai/gpt-oss-120b`, so anyone can look around without a key. Their timeline scores change with today's date.

## How it works

```
Files or notes ──> parsers ──> chunks ──> MiniLM embeddings ──> ChromaDB (one collection per project)
                                                                    │ search
                              scope, risk, blocker, draft and chat prompts ──> Groq or Gemini
                                                                    │ JSON
                         schema check ──> quote check against the files ──> score, charts and drafts
```

Rules written in code read task lists directly, so blocked, overdue and unowned tasks are found whatever the AI returns.

**Built with** Python, Streamlit, ChromaDB, ONNX Runtime (all-MiniLM-L6-v2), Pydantic, Plotly, Groq and Gemini.

## Run it on your computer

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

On Windows, use `.venv\Scripts\activate` for the second line. The search model (about 80 MB) downloads the first time you add a file.

## Deploy it on Streamlit Community Cloud

1. Create a new GitHub repository and upload everything in this folder, including the `.streamlit` folder. `streamlit_app.py` must be at the top level.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) and select **Create app**.
3. Choose your repository and branch, and set the main file to `streamlit_app.py`.
4. Optional: under **Advanced settings**, paste the lines you need from `.streamlit/secrets.toml.example` into **Secrets**.
5. Select **Deploy**.

### Choose who pays for AI use

| Setup | What happens |
|---|---|
| No key in Secrets | Each visitor adds their own free Groq or Gemini key in AI settings. Your quota is never used. |
| Your key in Secrets | Everyone can run the agents straight away, using your quota. A visitor's own key still takes priority. |

A visitor's key stays in memory for that visit. It is never written to disk.

### Before you share it

- **Storage is temporary.** Community Cloud can erase saved projects when the app restarts or is updated. Download a backup from **Workspace > Details** and restore it from **Projects**.
- **Each visitor gets a private workspace.** Its random code is in the page address. Anyone with that address can open, change and delete its projects.
- **Files go to an AI provider** when someone runs the agents, writes drafts or chats. Check the provider's terms before using confidential documents.

## Settings

All are optional. Set them as Streamlit secrets or environment variables.

| Name | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq` or `gemini` |
| `GROQ_API_KEY`, `GROQ_MODEL` | empty, `openai/gpt-oss-120b` | Shared Groq settings |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | empty, `gemini-3.7-flash` | Shared Gemini settings |
| `INSIGHTS_AGENT_PAUSE_SECONDS` | `0` | Wait between AI calls. `20` helps on Groq's free plan |
| `AGENT_MAX_BATCHES` | `5` | How much of a large project each agent reads |
| `MAX_UPLOAD_MB` | `20` | Largest file. Raise `maxUploadSize` in `.streamlit/config.toml` to match |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use fake AI replies, so they need no key.

## Project layout

```
streamlit_app.py    Start here: settings, navigation and the project switcher
projects.py         Projects, files, results, samples and backups
jobs.py             Runs the agents in the background
ui/                 Pages, findings lists and charts
app/                Parsing, search, agents, evidence checks and scoring
sample_docs/        Two sample projects with saved results
tests/              Automated tests
```

## Limits

- A verified quote proves the text exists, not that the AI understood it correctly. Review findings before acting on them.
- Scanned PDFs are not supported because the app does not read text from images.
- The health score is a guide based on the files provided, not a prediction.

## Licence

[MIT](LICENSE) © 2026 Akash Agarwal
