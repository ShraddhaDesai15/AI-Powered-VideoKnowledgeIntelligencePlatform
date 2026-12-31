\# Future Roadmap



This document separates the features currently implemented

from improvements planned for future releases.



\## Current implementation



\- FastAPI application with a unified dashboard.

\- Separate Video Analysis and Playlist Analysis workspaces.

\- YouTube caption retrieval and audio transcription fallback.

\- Audio processing using yt-dlp, FFmpeg and pydub.

\- Groq Whisper transcription fallback.

\- English video title and study-summary generation.

\- Local title and summary text caching.

\- BM25-style transcript retrieval for individual video Q\&A.

\- Transcript-based quiz generation and assessment.

\- Online research integration using DDGS and Groq.

\- Playlist retrieval using sentence embeddings and Qdrant.

\- Evaluation inputs for playlist retrieval.



\## P1 — Reliability



\- Verify quiz generation across different transcript lengths.

\- Reduce Groq token usage and handle provider rate limits.

\- Test online research and its search-provider fallback.

\- Improve API error messages and logging.

\- Add automated tests for both analysis workspaces.

\- Verify transcript-grounded answers and refusal behaviour.

\- Validate playlist citations and timestamps.



\## P2 — Persistent storage



\- Implement SQLite-based video metadata and transcript storage.

\- Cache transcripts by video ID and language.

\- Reuse previous video analysis when the same URL is submitted.

\- Persist video sessions, quiz attempts and assessment results.

\- Add a My Learning History section.

\- Add cache refresh and deletion controls.



\## P3 — Learning improvements



\- Preserve timestamps throughout individual-video processing.

\- Display supporting transcript evidence with answers.

\- Improve Hindi, English and Hinglish retrieval.

\- Improve quiz quality and concept-level feedback.

\- Add structured downloadable study notes.



\## P4 — Research and application improvements



\- Improve external source retrieval and verification.

\- Display source publication dates where available.

\- Add request limits, retries and token-usage monitoring.

\- Improve accessibility and responsive dashboard design.

\- Add authentication before multi-user deployment.



\## P5 — Deployment



\- Review inherited-code and dataset permissions.

\- Prepare deployment documentation.

\- Configure production secrets securely.

\- Add persistent storage, backups and health monitoring.



\## Important implementation note



SQLite persistence, permanent learner history, cross-restart

sessions and complete same-URL analysis reuse are planned features.

They must not be described as implemented until completed and tested.
