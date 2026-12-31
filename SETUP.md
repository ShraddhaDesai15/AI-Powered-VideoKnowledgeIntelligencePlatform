# Run the AI-Powered Video Knowledge Intelligence Platform Locally

This guide is for running the existing project and its prebuilt YouTube DSA playlist data. It is not an instruction to rebuild the entire lecture corpus.

## What is already prepared

The playlist dataset is intended to ship with the repository:

- 126 cached lecture transcripts under `transcripts/`.
- A prebuilt vector artifact at `index/vectors.npz`.
- Playlist metadata/chunks used to return lecture titles and timestamp references.

When these artifacts are present in the clone, a new user does **not** need a GPU, does not need to transcribe the 68-hour playlist again, and does not need a hosted Qdrant account for local use. The query embedding model still needs to be available locally; the first run may download `all-MiniLM-L6-v2` (approximately 87 MB, depending on the model snapshot and cache state).

The separate **Video Analysis** workspace accepts an individual YouTube URL. It first attempts to retrieve captions. When captions are unavailable, its audio fallback can download/process audio and use the configured transcription provider. That separate workflow may use FFmpeg/FFprobe and API quota; it is not required just to search the prebuilt playlist.

## 1. Requirements

- Windows 10/11 and PowerShell (commands below are Windows-oriented).
- Python 3.11 or 3.12.
- `uv` installed and available in PowerShell.
- Internet access for package/model downloads and API requests.
- A personal Groq API key for the current integrated Video Analysis features and any playlist-answer path configured to use Groq.

Install `uv` using the official guide: <https://docs.astral.sh/uv/getting-started/installation/>.

## 2. Clone and install

Use the URL of your GitHub repository:

```powershell
git clone <YOUR_REPOSITORY_URL>
Set-Location .\AI-Powered-Video-Knowledge-Intelligence-Platform
uv python install 3.11
uv sync
```

If you cloned into a differently named directory, change into the folder that contains `pyproject.toml`, `uv.lock`, `api/`, `video_learning/`, and `ytrag/`.

## 3. Add your API key

Create your private local environment file:

```powershell
Copy-Item .env.example .env
notepad .env
```

The current checked-in `.env.example` exposes `GROQ_API_KEY`. Add your own key from <https://console.groq.com/keys>:

```text
GROQ_API_KEY=your_personal_groq_api_key
```

Never commit `.env`, share it, or paste its value into screenshots. Commit only `.env.example` with placeholders.

**Provider note:** Gemini is not listed in the currently reviewed `.env.example`. Do not assume `GEMINI_API_KEY` works merely because a previous design draft mentioned it. Use Gemini only after confirming that the current `ytrag/config.py` and active answer-generation path explicitly support it and the matching variable is documented in `.env.example`.

## 4. Check that the prebuilt playlist data is present

From the project root, run:

```powershell
Test-Path .\index\vectors.npz
(Get-ChildItem .\transcripts -Filter *.json -File).Count
```

The expected result for the supplied dataset is `True` and approximately `126` transcript files. If the files are absent, the clone does not contain the prebuilt data; do not delete any local copy you may have. Restore the data bundle or use the re-indexing workflow in section 8.

## 5. Load and check the prebuilt index

First check the commands exposed by the installed project:

```powershell
uv run ytrag --help
```

If the help output lists the `load` subcommand, load the shipped vector artifact into the local vector store:

```powershell
uv run ytrag load
```

Then use the available status/preflight commands shown by `ytrag --help` (for example, `uv run ytrag stats` or `uv run ytrag preflight`) to confirm that the expected collection and vectors are available.

The `load` command must be present in the actual CLI for the command above to work. If it is not listed, do not guess another import command and do not run `reindex` as a substitute without checking the current `ytrag/cli.py` and `ytrag/index.py` implementation.

No remote Qdrant account is needed when the project is configured to use its local Qdrant storage. A hosted Qdrant URL/API key is only needed if the configuration is deliberately switched to a remote cluster.

## 6. Start the integrated application

The integrated dashboard includes both **Playlist Analysis** and **Video Analysis**. Start it from the project root:

```powershell
uv run python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Open:

<http://127.0.0.1:8000>

Useful health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Stop the server by pressing `Ctrl+C` in the same PowerShell window. The integrated app is started with `api.main:app`; do not substitute `uv run ytrag serve` unless you specifically intend to run the separate CLI web server and have confirmed that command in `uv run ytrag --help`.

## 7. Playlist CLI commands

These commands are useful for testing the playlist pipeline without opening the integrated dashboard. Run them from the project root:

```powershell
uv run ytrag search "sliding window"
uv run ytrag ask "kadane's algorithm intuition"
uv run ytrag stats
```

`search` is retrieval-focused. `ask` also invokes the configured language model and therefore uses API quota. Exact options can be checked with:

```powershell
uv run ytrag search --help
uv run ytrag ask --help
```

## 8. Rebuilding the playlist index (optional)

You normally do **not** need to re-transcribe or re-embed the supplied corpus when the prebuilt data and matching index are available.

Re-index only when you intentionally change the embedding model, chunking settings, or source transcripts, or when the vector artifact must be regenerated:

```powershell
uv run ytrag reindex
```

Re-indexing regenerates embeddings and can take longer than loading the prebuilt index. Back up `index/` and `transcripts/` before running it. Do not change the embedding model without also creating/rebuilding a compatible vector collection.

The last confirmed running playlist configuration used `all-MiniLM-L6-v2` with 384-dimensional vectors. A different model such as `BAAI/bge-m3` requires a compatible index/collection and should not be mixed with the existing vectors.

## 9. First-run checklist

1. `uv sync` completes successfully.
2. `.env` contains your own `GROQ_API_KEY`.
3. `index/vectors.npz` exists and the expected transcript files are present.
4. `uv run ytrag --help` shows the commands you intend to use.
5. The prebuilt index is loaded/available according to the current CLI and local Qdrant configuration.
6. The integrated app starts and `/health` responds successfully.
7. Playlist Analysis returns a relevant excerpt and timestamp for a known topic.
8. Video Analysis can be tested separately with a public YouTube URL.

## 10. Troubleshooting

| Symptom | What to check |
|---|---|
| `GROQ_API_KEY` missing | Confirm that `.env` exists in the project root and contains your own key. |
| `index/vectors.npz` not found | Confirm that the repository/data bundle includes the prebuilt index and that PowerShell is in the project root. |
| No playlist transcripts found | Check that `transcripts/` contains the expected JSON files. |
| Embedding dimension/model mismatch | Use the model compatible with the shipped vectors, or back up and rebuild a separate compatible index. |
| Qdrant local storage is locked | Stop another process using the same local Qdrant storage before starting another process against it. |
| API quota error | Check the provider dashboard and reduce repeated LLM-backed calls. `search` may be usable without an LLM, depending on the CLI implementation. |
| Hugging Face unauthenticated warning | It may be informational if model download continues successfully. |
| Port 8000 already in use | Stop the other server or start Uvicorn on another port, such as `8001`. |

## Important current-version limitations

- Playlist Analysis and individual Video Analysis are separate retrieval paths. Playlist Analysis uses the existing vector/Qdrant pipeline; individual Video Analysis uses BM25-style lexical retrieval over the selected video's transcript chunks.
- Video-learning sessions are currently held in Python process memory and can be cleared by a server restart or session expiry.
- SQLite persistence, permanent learning history, authentication, and cross-restart session restoration are not implemented in this version.
- Online research synthesizes search-result information; a displayed source link does not guarantee that the full linked page was retrieved and independently verified.
