RAG Architecture and Design Notes
This document describes the current integrated application's retrieval architecture. It replaces the older single-pipeline plan as the operational reference for this release. It deliberately distinguishes the playlist RAG system from the individual-video retrieval system.
1. Product goal
The platform supports two different learning workflows:
1. Search a pre-indexed lecture playlist and navigate to the relevant place in a lecture.
2. Analyze one YouTube video, study its transcript, ask transcript-grounded questions, research a topic separately, and practise with a quiz.
The timestamp is important in Playlist Analysis: a useful retrieval result should identify the relevant lecture and time, not merely return an unlocated text answer.
2. System overview
                         FastAPI dashboard
                                |
                +---------------+---------------+
                |                               |
          Playlist Analysis                Video Analysis
                |                               |
          ytrag package                  video_learning package
                |                               |
      playlist transcript/index          selected YouTube video
                |                               |
        chunk + embed + Qdrant          captions / audio transcription
                |                               |
       vector similarity retrieval       transcript text and chunks
                |                               |
     grounded answer + timestamps        BM25-style lexical retrieval
                                                |
                                      Groq-backed answer generation
These paths must remain isolated. The single-video workflow must not mutate or rebuild the existing playlist collection.
3. Playlist Analysis: semantic vector retrieval
Purpose
Search the indexed lecture playlist for passages semantically related to a student's Hinglish or English question, and return the relevant lecture/time references.
Current components
- ytrag/playlist.py — playlist/video discovery and media handling.
- ytrag/transcribe.py — transcript generation and cache-related logic.
- ytrag/chunk.py — timestamp-aware chunk creation.
- ytrag/embed.py — sentence embedding generation.
- ytrag/index.py — Qdrant index operations and retrieval.
- ytrag/answer.py — retrieval filtering, grounded answer generation, and citation mapping.
- ytrag/evaluate.py — evaluation against the golden question set.
- ytrag/cli.py — command-line interface.
Current working configuration
The last confirmed application startup loaded all-MiniLM-L6-v2 with a 384-dimensional embedding space and initialized Playlist Analysis successfully. The working dataset previously reported 126 videos and approximately 2,933 chunks. These are observations of the current local dataset, not guaranteed defaults for every clone.

Do not assume that the alternative BAAI/bge-m3 1024-dimensional configuration from the original build brief is active. Changing embedding model or vector dimension requires a compatible new collection/reindex; do not point a new dimension at an incompatible existing collection.
Retrieval flow
1. The student submits a playlist question.
2. The configured embedding model converts the query into a vector.
3. Qdrant returns the nearest indexed chunks and their metadata.
4. The answer pipeline applies its configured relevance/grounding checks.
5. The LLM receives the question and selected evidence, not the entire playlist transcript corpus.
6. The response maps citations back to the source video and timestamp so the interface can link or seek to that location.
The precise collection name, connection mode, score/distance semantics, and environment-variable names must be read from the current ytrag/config.py, ytrag/index.py, and .env.example; do not infer these from an older architecture draft.
Important engineering rules
- Preserve transcript timestamps through chunking and citation generation.
- Keep chunk identifiers deterministic so re-ingestion/upsert does not create duplicates.
- Do not replace timestamp-aware chunking with a generic flat-text splitter unless the timestamp metadata is preserved.
- Reject weak or irrelevant evidence rather than attaching plausible but unrelated timestamps to an answer.
- Keep a golden evaluation set with answerable and intentionally unanswerable questions.
- Back up the current index/ and transcripts/ before any re-ingest, reindex, model, or chunk-size experiment.
4. Video Analysis: transcript retrieval for one selected video
Purpose
Let a learner analyze one video independently of the playlist index.
Current components
- api/main.py — API orchestration and in-memory video session handling.
- video_learning/audio_processor.py — audio download/processing and temporary-file handling.
- video_learning/transcriber.py — caption retrieval and transcription fallback.
- video_learning/summarizer.py — English title and study-summary generation.
- video_learning/extractor.py — optional structured insight extraction.
- video_learning/rag_engine.py — single-video transcript retrieval and grounded Q&A.
- video_learning/research.py — separate online research workflow.
- video_learning/quiz_generator.py — transcript-based quiz generation.
- video_learning/assessment.py — quiz response scoring/feedback.
Processing flow
1. The learner submits a YouTube URL.
2. The application extracts the video ID and attempts to retrieve available YouTube captions.
3. When captions are unavailable, the audio fallback may use yt-dlp, FFmpeg/FFprobe, and a Whisper-based transcription service. This is why FFmpeg/FFprobe are part of the current Windows setup instructions.
4. The transcript is used to generate an English title and study summary.
5. The transcript is divided into text chunks for question retrieval.
6. For each video-grounded question, the VideoRAGChain in video_learning/rag_engine.py retrieves relevant chunks with a BM25-style lexical scoring approach, then passes those excerpts to the Groq-backed LLM.
7. The model is instructed to answer only from the retrieved transcript evidence and to say when the transcript does not support an answer.
Retrieval details confirmed in the current rag_engine.py
- Text chunks are approximately 2,200 characters with a 250-character overlap by default.
- The retriever tokenizes text and calculates BM25-style term relevance using document frequency and document length.
- The default retrieval count is five chunks, with a bounded maximum.
- This is lexical retrieval, not dense-vector/Qdrant retrieval.
The current video Q&A should therefore be described as BM25-style transcript retrieval plus LLM generation, not as embedding-based vector RAG.
5. Online Research is a separate path
Online Research is not the same as video-grounded Q&A. It searches for external information (currently through DDGS/search-result data) and asks the LLM to synthesize a response with source links. The current implementation does not guarantee that every linked page has been fully fetched and independently verified. Displayed research findings should be distinguished from claims supported by the selected video's transcript.
6. Quiz and assessment
- Quiz questions are generated from the selected video's transcript.
- The intended learner-facing language is English for the question, options, correct answer, and explanation, even when the original transcript is Hindi or Hinglish.
- The generator validates the expected question structure and option/correct-answer consistency.
- Assessment scores the submitted responses and provides feedback.
- Quiz attempts are not yet persisted as permanent learner history.
7. State and persistence
Data	Current behavior	Persistence status
Playlist vector index	Existing Qdrant-backed playlist index	Kept separately from Video Analysis
Playlist transcript files	Existing local transcripts/ artifacts	Local data; review before redistribution
Individual video transcript/title/summary cache	Local cache behavior may reuse generated work	Not a relational database
Active video session	Python in-memory session store	Lost on server restart; session expiry applies
Chat/research/quiz history	No permanent learner-history database	Not implemented
SQLite	Planned	Not implemented
Do not describe SQLite, permanent sessions, authentication, cross-device history, or durable quiz attempts as current capabilities.
8. The supplied YT Lecture RAG build brief: what remains design guidance
The earlier build brief describes a particular target configuration: BAAI/bge-m3 at 1024 dimensions, Qdrant Cloud, batched local faster-whisper large-v3, and a no-FFmpeg audio path. That is useful historical design context, but it is not an accurate description of every setting in the current integrated release.

For this release:
- The last confirmed running playlist embedder is all-MiniLM-L6-v2 at 384 dimensions.
- The running Windows application detected FFmpeg and FFprobe; the video audio fallback relies on those tools.
- Playlist data is present in local project folders (index/ and transcripts/) and the actual Qdrant location/connection mode must be confirmed from the checked-in config before documenting it as Cloud or local.
- Video Analysis uses a different transcript retriever (VideoRAGChain) and should not be conflated with the playlist embedding pipeline.
Treat the build brief as a design reference. Before adopting any of its model, deployment, speed, or storage claims, implement and benchmark that change in this codebase and update this document from the actual code/configuration.
9. Safe change sequence
1. Back up index/ and transcripts/ before playlist pipeline changes.
2. Make changes inside the relevant pipeline (ytrag/ or video_learning/) rather than altering both at once.
3. Run focused tests for the changed component.
4. Run the integrated application and test both Playlist Analysis and Video Analysis.
5. Compare playlist retrieval with the existing golden evaluation cases and verify that cited timestamps still point to the relevant passage.
6. Update this document when the actual implementation changes.
10. Planned improvements
The next architecture steps are recorded in [FUTURE_ROADMAP.md](FUTURE_ROADMAP.md), including persistent SQLite storage, learner history, better transcript evidence/timestamps, research-source verification, token/cost controls, and broader regression tests.