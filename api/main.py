"""FastAPI application for playlist analysis and individual video learning."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import APIStatusError, RateLimitError
from pydantic import BaseModel, Field

from ytrag import config
from ytrag.answer import answer as answer_question
from ytrag.answer import search_only
from ytrag.index import stats as index_stats


STATIC_DIR = Path(__file__).resolve().parent / "static"

# Individual video sessions are kept separately from playlist/Qdrant data.
# This is a local-development, single-process session store.
VIDEO_SESSION_TTL_SECONDS = 4 * 60 * 60

_VIDEO_SESSIONS: dict[str, dict] = {}
_VIDEO_LOCK = RLock()


# ---------------------------------------------------------
# APPLICATION STARTUP
# ---------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the existing playlist embedding model before accepting requests."""

    from ytrag.embed import get_embedder

    print("Loading playlist embedding model (first run may download it)...", flush=True)

    embedder = get_embedder()

    print(
        f"Playlist search ready: {embedder.name} ({embedder.dim}-dim)",
        flush=True,
    )

    yield


app = FastAPI(
    title="Padho with Pratyush AI Learning",
    version="0.2.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------
# REQUEST MODELS
# ---------------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=config.MAX_QUESTION_CHARS,
    )

    top_k: int = Field(
        default=config.TOP_K,
        ge=1,
        le=20,
    )


class VideoAnalyzeRequest(BaseModel):
    url: str = Field(
        ...,
        min_length=8,
        max_length=2048,
    )

    language: str = Field(
        default="auto",
        pattern="^(auto|hi|en|hindi|english)$",
    )


class VideoQuestionRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=8,
        max_length=64,
    )

    question: str = Field(
        ...,
        min_length=1,
        max_length=1500,
    )


class VideoResearchRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=8,
        max_length=64,
    )

    question: str = Field(
        ...,
        min_length=1,
        max_length=1500,
    )

    max_results: int = Field(
        default=5,
        ge=1,
        le=8,
    )


class VideoQuizRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=8,
        max_length=64,
    )

    num_questions: int = Field(
        default=5,
        ge=3,
        le=10,
    )

    difficulty: str = Field(
        default="medium",
        pattern="^(easy|medium|hard)$",
    )


class VideoAssessmentRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=8,
        max_length=64,
    )

    quiz_id: str = Field(
        ...,
        min_length=8,
        max_length=64,
    )

    answers: dict[str, str] = Field(
        default_factory=dict,
    )


# ---------------------------------------------------------
# RATE LIMITING
# ---------------------------------------------------------

# This preserves the existing per-client rate limiter.
_HITS: dict[str, deque] = defaultdict(deque)


def _rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"

    now = time.monotonic()

    window = _HITS[client]

    while window and now - window[0] > config.RATE_LIMIT_WINDOW_SECONDS:
        window.popleft()

    if len(window) >= config.RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Slow down — max {config.RATE_LIMIT_REQUESTS} requests per "
                f"{config.RATE_LIMIT_WINDOW_SECONDS}s."
            ),
        )

    window.append(now)


# ---------------------------------------------------------
# VIDEO SESSION MANAGEMENT
# ---------------------------------------------------------

def _cleanup_expired_video_sessions() -> None:
    """Remove individual video sessions older than four hours."""

    now = time.time()

    with _VIDEO_LOCK:
        expired_sessions = [
            session_id
            for session_id, data in _VIDEO_SESSIONS.items()
            if now - data.get("created_at", now) > VIDEO_SESSION_TTL_SECONDS
        ]

        for session_id in expired_sessions:
            _VIDEO_SESSIONS.pop(session_id, None)


def _get_video_session(session_id: str) -> dict:
    """Return an active video session or raise an HTTP 404 error."""

    _cleanup_expired_video_sessions()

    with _VIDEO_LOCK:
        session = _VIDEO_SESSIONS.get(session_id)

    if not session:
        raise HTTPException(
            status_code=404,
            detail=(
                "Video session not found or expired. "
                "Please analyze the YouTube URL again."
            ),
        )

    return session


# ---------------------------------------------------------
# EXISTING PLAYLIST ANALYSIS ROUTES
# ---------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
        "features": [
            "playlist_analysis",
            "video_analysis",
            "video_qa",
            "web_research",
            "quiz",
            "assessment",
        ],
    }


@app.get("/stats")
def stats():
    """Return the existing playlist index statistics."""

    info = index_stats()

    # Preserve the original dashboard response behaviour.
    info.pop("videos", None)

    return info


@app.post("/search")
def search(payload: AskRequest, request: Request):
    """Search the existing playlist index without making an LLM call."""

    return search_only(
        payload.question,
        top_k=payload.top_k,
    )


@app.post("/ask")
def ask(payload: AskRequest, request: Request):
    """Answer questions using the existing playlist knowledge base."""

    _rate_limit(request)

    try:
        return answer_question(
            payload.question,
            top_k=payload.top_k,
        )

    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=(
                "The language model's usage quota is exhausted. "
                "Try again later."
            ),
        ) from exc

    except APIStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Language model error: {exc.status_code}",
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


@app.get("/meta")
def meta():
    """Return metadata for the existing indexed playlist."""

    from ytrag.transcribe import cached_video_ids, load_transcript

    ids = cached_video_ids()

    seconds = 0.0

    for video_id in ids:
        data = load_transcript(video_id)

        if data and data.get("segments"):
            seconds += data["segments"][-1]["end"]

    return {
        "lectures": len(ids),
        "hours": round(seconds / 3600, 1),
    }


# ---------------------------------------------------------
# INDIVIDUAL VIDEO ANALYSIS
# ---------------------------------------------------------

@app.post("/video/analyze")
def video_analyze(payload: VideoAnalyzeRequest):
    """
    Analyze one user-submitted YouTube video.

    This pipeline is independent of the playlist Qdrant collection.
    """

    from video_learning.audio_processor import (
        cleanup_audio,
        process_input,
    )

    from video_learning.extractor import extract_video_insights

    from video_learning.rag_engine import build_rag_chain

    from video_learning.summarizer import (
        generate_title,
        summarize,
    )

    from video_learning.transcriber import (
        extract_video_id,
        transcribe_all,
        try_youtube_captions,
    )

    chunks: list[str] = []

    try:
        video_id = extract_video_id(payload.url)

        print(
            f"Starting independent video analysis for {video_id}...",
            flush=True,
        )

        # Decide which caption languages to try first.
        selected_language = payload.language.lower()

        if selected_language in {"hi", "hindi"}:
            caption_languages = ("hi", "en")
            whisper_language = "auto"

        elif selected_language in {"en", "english"}:
            caption_languages = ("en", "hi")
            whisper_language = "english"

        else:
            caption_languages = ("en", "hi")
            whisper_language = "auto"

        # -------------------------------------------------
        # STEP 1: TRY EXISTING YOUTUBE CAPTIONS
        # -------------------------------------------------

        caption_text = try_youtube_captions(
            payload.url,
            languages=caption_languages,
        )

        if caption_text:
            transcript = caption_text
            transcription_method = "YouTube captions"

            print(
                "Existing YouTube captions retrieved successfully.",
                flush=True,
            )

        else:
            # -------------------------------------------------
            # STEP 2: DOWNLOAD AUDIO AND USE GROQ WHISPER
            # -------------------------------------------------

            print(
                "Captions unavailable. Starting audio transcription...",
                flush=True,
            )

            chunks = process_input(payload.url)

            transcript = transcribe_all(
                chunks,
                language=whisper_language,
            )

            transcription_method = "Groq Whisper"

        if not transcript or len(transcript.strip()) < 20:
            raise ValueError(
                "The video did not produce enough transcript text to analyze."
            )

        # -------------------------------------------------
        # STEP 3: GENERATE ENGLISH TITLE
        # -------------------------------------------------

        print(
            "Generating English video title...",
            flush=True,
        )

        title = generate_title(transcript)

        # -------------------------------------------------
        # STEP 4: GENERATE ENGLISH STUDY SUMMARY
        # -------------------------------------------------

        print(
            "Generating English study summary...",
            flush=True,
        )

        summary = summarize(transcript)

        # -------------------------------------------------
        # STEP 5: BUILD TRANSCRIPT-ONLY Q&A
        # -------------------------------------------------

        rag_chain = build_rag_chain(transcript)

        # -------------------------------------------------
        # STEP 6: EXTRACT LEARNING INSIGHTS
        # -------------------------------------------------

        try:
            insights = extract_video_insights(transcript)

        except Exception as exc:
            # A failure in optional insight extraction should not discard
            # a successfully transcribed and summarized video.
            print(
                f"Optional transcript insight extraction failed: {exc}",
                flush=True,
            )

            insights = {
                "action_items": (
                    "Could not generate action items. "
                    "You can still use transcript Q&A."
                ),
                "key_decisions": (
                    "Could not generate key conclusions."
                ),
                "open_questions": (
                    "Could not generate open questions."
                ),
            }

        # -------------------------------------------------
        # STEP 7: CREATE VIDEO LEARNING SESSION
        # -------------------------------------------------

        session_id = uuid4().hex

        created_at = time.time()

        with _VIDEO_LOCK:
            _VIDEO_SESSIONS[session_id] = {
                "created_at": created_at,
                "video_id": video_id,
                "url": payload.url,
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "rag": rag_chain,
                "quizzes": {},
            }

        print(
            f"Video analysis completed successfully: {video_id}",
            flush=True,
        )

        return {
            "session_id": session_id,
            "video_id": video_id,
            "title": title,
            "summary": summary,
            "action_items": insights["action_items"],
            "key_decisions": insights["key_decisions"],
            "open_questions": insights["open_questions"],
            "transcription_method": transcription_method,
            "transcript_characters": len(transcript),
            "message": (
                "Video analyzed successfully. "
                "You can now ask questions or generate a quiz."
            ),
        }

    except HTTPException:
        raise

    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="Groq usage quota reached. Please retry later.",
        ) from exc

    except APIStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"AI provider error: {exc.status_code}",
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Video analysis failed: {exc}",
        ) from exc

    finally:
        # Remove temporary audio chunks and their parent WAV.
        if chunks:
            cleanup_audio(chunks)


# ---------------------------------------------------------
# VIDEO TRANSCRIPT QUESTION ANSWERING
# ---------------------------------------------------------

@app.post("/video/ask")
def video_ask(
    payload: VideoQuestionRequest,
    request: Request,
):
    """Answer questions using only the selected video's transcript."""

    from video_learning.rag_engine import ask_question

    _rate_limit(request)

    session = _get_video_session(payload.session_id)

    try:
        answer = ask_question(
            session["rag"],
            payload.question,
        )

        return {
            "title": session["title"],
            "question": payload.question,
            "answer": answer,
            "grounded_in_video_transcript": True,
        }

    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="Groq usage quota reached. Please retry later.",
        ) from exc

    except APIStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"AI provider error: {exc.status_code}",
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Video Q&A failed: {exc}",
        ) from exc


# ---------------------------------------------------------
# ONLINE RESEARCH
# ---------------------------------------------------------

@app.post("/video/research")
def video_research(
    payload: VideoResearchRequest,
    request: Request,
):
    """Answer research questions using live web search results."""

    from video_learning.research import research_answer

    _rate_limit(request)

    session = _get_video_session(payload.session_id)

    contextual_question = (
        f"The user is studying a video titled '{session['title']}'. "
        f"Answer this research question with current web sources: "
        f"{payload.question}"
    )

    try:
        result = research_answer(
            contextual_question,
            max_results=payload.max_results,
        )

        return {
            **result,
            "question": payload.question,
            "research_mode": "live_web_search",
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Online research failed: {exc}",
        ) from exc


# ---------------------------------------------------------
# QUIZ GENERATION
# ---------------------------------------------------------

@app.post("/video/quiz")
def video_quiz(
    payload: VideoQuizRequest,
    request: Request,
):
    """Generate multiple-choice questions from the selected transcript."""

    from video_learning.quiz_generator import generate_quiz

    _rate_limit(request)

    session = _get_video_session(payload.session_id)

    try:
        questions = generate_quiz(
            session["transcript"],
            num_questions=payload.num_questions,
            difficulty=payload.difficulty,
        )

        quiz_id = uuid4().hex

        # Keep the answer key on the server.
        session["quizzes"][quiz_id] = questions

        # Do not reveal correct answers or explanations before submission.
        public_questions = [
            {
                key: value
                for key, value in question.items()
                if key not in {"correct_answer", "explanation"}
            }
            for question in questions
        ]

        return {
            "quiz_id": quiz_id,
            "title": session["title"],
            "difficulty": payload.difficulty,
            "questions": public_questions,
        }

    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="Groq usage quota reached. Please retry later.",
        ) from exc

    except APIStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"AI provider error: {exc.status_code}",
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Quiz generation failed: {exc}",
        ) from exc


# ---------------------------------------------------------
# QUIZ ASSESSMENT
# ---------------------------------------------------------

@app.post("/video/assess")
def video_assess(payload: VideoAssessmentRequest):
    """Evaluate quiz answers and identify strong and weak concepts."""

    from video_learning.assessment import assess_answers

    session = _get_video_session(payload.session_id)

    quiz = session.get("quizzes", {}).get(payload.quiz_id)

    if not quiz:
        raise HTTPException(
            status_code=404,
            detail=(
                "Quiz not found. "
                "Generate a new quiz and try again."
            ),
        )

    try:
        return assess_answers(
            quiz,
            payload.answers,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Assessment failed: {exc}",
        ) from exc


# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------

@app.get("/")
def index():
    return FileResponse(
        STATIC_DIR / "index.html"
    )


app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)