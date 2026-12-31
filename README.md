AI-Powered Video Knowledge Intelligence Platform
An integrated learning application that helps students study individual YouTube videos and search an indexed lecture playlist. It combines transcript processing, AI-generated study material, transcript-grounded question answering, timestamp-aware playlist retrieval, online research, quizzes, and assessment in one FastAPI dashboard.
Project status: Intermediate local-development release. The two analysis workspaces are integrated, but persistent learner accounts/history and a SQLite database are not implemented yet.

Features
1. Video Analysis
- Accepts a YouTube video URL.
- Retrieves available YouTube captions; when captions are unavailable, the audio-processing/transcription fallback may be used.
- Generates an English video title and study summary from the transcript.
- Answers questions using evidence retrieved from that video's transcript.
- Provides a separate online-research mode that searches the web and synthesizes search-result information with source links.
- Generates multiple-choice quizzes with English questions, options, answers, and explanations, then assesses submitted answers.
2. Playlist Analysis
- Searches the existing indexed lecture playlist.
- Uses semantic vector retrieval with the all-MiniLM-L6-v2 embedding model (384 dimensions in the current working configuration).
- Returns relevant lecture excerpts and timestamp-aware YouTube references.
- Keeps the playlist retrieval/indexing implementation in the separate ytrag/ package.
3. Dashboard and API
- FastAPI backend with a single-page HTML dashboard.
- Video Analysis and Playlist Analysis are presented as separate workspaces.
- API endpoints are available through FastAPI; interactive API documentation is normally available at /docs.
Architecture at a glance
                         FastAPI + HTML dashboard
                                   |
                    +--------------+--------------+
                    |                             |
              Video Analysis                Playlist Analysis
                    |                             |
             YouTube URL                 Existing playlist index
                    |                             |
          captions / audio fallback       ytrag ingestion and chunks
                    |                             |
                transcript                sentence embeddings
                    |                             |
        +-----------+-----------+              Qdrant
        |           |           |                 |
      title/      video Q&A   quiz and        semantic retrieval
      summary       |        assessment            |
                    |                             |
          BM25-style transcript               grounded answer
              retrieval                       + timestamps
The two retrieval paths are intentionally different:
- Playlist Analysis: vector/semantic retrieval through the existing ytrag and Qdrant pipeline.
- Video Analysis: a BM25-style lexical retriever over chunks from the selected video's transcript (video_learning/rag_engine.py). Do not describe this path as Qdrant/vector retrieval.
Technology
- Python 3.11 or 3.12
- uv for environment and dependency management
- FastAPI and Uvicorn
- Groq and LangChain-Groq for supported LLM tasks
- yt-dlp and YouTube Transcript API for YouTube media/captions
- FFmpeg and FFprobe for the audio-processing fallback
- sentence-transformers with all-MiniLM-L6-v2 for the current playlist embedding configuration
- Qdrant for the playlist vector index
- DDGS for web search in the online-research feature
The exact dependency versions are managed by pyproject.toml and uv.lock.
Repository structure
YT/
├── api/                       # FastAPI application and dashboard assets
│   └── static/
│       └── index.html         # Single-page user interface
├── video_learning/            # Individual-video pipeline
│   ├── audio_processor.py
│   ├── transcriber.py
│   ├── summarizer.py
│   ├── extractor.py
│   ├── rag_engine.py
│   ├── research.py
│   ├── quiz_generator.py
│   └── assessment.py
├── ytrag/                     # Playlist ingestion, indexing, retrieval and CLI
├── eval/                      # Retrieval evaluation inputs
├── index/                     # Local playlist index artifacts (machine/data dependent)
├── transcripts/               # Cached playlist transcripts (data; review before sharing)
├── main.py                    # CLI convenience entry point
├── pyproject.toml             # Project metadata and dependencies
├── uv.lock                    # Locked dependency resolution
├── .env.example               # Environment-variable template; placeholders only
├── SETUP.md                   # Clone, install, load the prebuilt data, and run
├── RAGPLAN.md                 # Current retrieval architecture and design notes
└── FUTURE_ROADMAP.md           # Planned work, not yet implemented
Generated folders such as .venv/, .video_learning_cache/, downloads/, video_learning_test_output/, and backup_dashboard/ are local development artifacts and are not required as source files for a clean clone.
Requirements
1. Windows 10/11 with PowerShell (the documented workflow below is Windows-oriented).
2. Python 3.11 or 3.12.
3. uv installed and available in PowerShell.
4. FFmpeg and FFprobe installed and available on PATH for the audio fallback.
5. Internet access for package/model downloads, YouTube access, Groq API calls, and online research.
6. Your own API credentials in a local .env file. At minimum, Video Analysis requires GROQ_API_KEY. Preserve any other variables shown in .env.example for the playlist/Qdrant configuration.
Local setup (Windows PowerShell)
1. Clone the repository
git clone <YOUR_GITHUB_REPOSITORY_URL>
Set-Location .\AI-Powered-Video-Knowledge-Intelligence-Platform
The project root is the directory containing pyproject.toml, uv.lock, api/, video_learning/, and ytrag/. If you cloned into a differently named directory, use that directory instead.
2. Install Python and dependencies
uv python install 3.11
uv sync
3. Configure environment variables
Copy-Item .env.example .env
notepad .env
Add your own API keys. Never commit .env; commit only .env.example with placeholder values.
4. Install FFmpeg
Install a Windows FFmpeg build and add the bin directory containing both ffmpeg.exe and ffprobe.exe to your Windows PATH. Open a new PowerShell window and verify:
ffmpeg -version
ffprobe -version
5. Start the application
uv run python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
Open http://127.0.0.1:8000. API documentation is normally available at http://127.0.0.1:8000/docs.

Stop the server with Ctrl+C in the PowerShell window.
Prebuilt playlist data and first-time use
This release is intended to include the existing playlist dataset: 126 cached transcript JSON files under transcripts/ and the prebuilt vector artifact index/vectors.npz. When these files are present in the GitHub clone, learners do not need a GPU or to transcribe and embed the full playlist again. The first local query may still download the all-MiniLM-L6-v2 query-embedding model.

The playlist index is designed to run with local Qdrant storage, so a hosted Qdrant account is not required for the local workflow. Confirm that the shipped data is present after cloning. Follow [SETUP.md](SETUP.md) for the first-run checks and the command exposed by the current CLI to load/verify the prebuilt index. Do not delete or rebuild index/ or transcripts/ unless you have made a separate backup.

The individual Video Analysis workspace is a separate workflow. It can retrieve captions for a selected YouTube video and may use its audio/transcription fallback when captions are unavailable; that feature is not needed just to search the prebuilt playlist.
First-run smoke test
1. Open /health and confirm the API reports a healthy status.
2. Open Playlist Analysis and search for a topic known to exist in the indexed lectures. Check the excerpt, video and timestamp link.
3. Open Video Analysis and submit a public YouTube URL.
4. Confirm that the title and study summary appear.
5. Ask a question that the selected video's transcript explicitly answers, using the video-grounded mode.
6. Try Online Research and inspect the source links separately from transcript-grounded answers.
7. Generate a quiz, confirm that questions/options/answers/explanations are in English, submit it, and review the assessment.
Known limitations in this release
- Video-learning sessions are stored in Python process memory and can expire after approximately four hours. A server restart clears them; after a refresh or restart, analyze the video again before continuing its follow-up tasks.
- SQLite persistence, user accounts, permanent learning history, and cross-restart session restoration are not implemented.
- Online research currently synthesizes search-result information. A source link does not guarantee that the complete linked page was retrieved and independently verified.
- The individual-video Q&A uses BM25-style lexical retrieval, while Playlist Analysis uses semantic vector retrieval. These are separate systems.
- Model-provider quotas and YouTube availability can affect transcription, summaries, research, and quiz generation.
Development notes
- Keep ytrag/, index/, and transcripts/ safe when changing Video Analysis. Playlist data must not be rebuilt as a side effect of unrelated video-feature changes.
- Keep secrets out of source control and screenshots.
- Run the smoke test after changes to either retrieval pipeline.
- See [SETUP.md](SETUP.md) for installation and first-run instructions, [RAGPLAN.md](RAGPLAN.md) for the current retrieval design, and [FUTURE_ROADMAP.md](FUTURE_ROADMAP.md) for planned improvements.
Attribution and licensing
This project contains integration and development work based on an existing learning-project codebase. Before making the repository public or adding a license, verify the original source repository's terms and identify which files/code are inherited, modified, or newly written. Do not imply that third-party code, course content, transcripts, or video data are wholly original. See the source repository: https://github.com/perryvegehan/padho_with_pratyush_Ai_Enginner.

No license is declared by this README. Add a license only after confirming that you have the right to license every included code component.