
"""YouTube caption retrieval and Groq Whisper transcription fallback."""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from pydub import AudioSegment
from youtube_transcript_api import YouTubeTranscriptApi


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

_client: Groq | None = None


def _get_client() -> Groq:
    """Create the Groq client only when transcription is needed."""

    global _client

    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is missing from the main project's .env file."
            )

        _client = Groq(api_key=api_key)

    return _client


def extract_video_id(url_or_id: str) -> str:
    """Extract a YouTube 11-character video ID."""

    value = (url_or_id or "").strip()

    match = re.search(
        r"(?:youtube\.com/watch\?(?:[^#]*&)?v=|youtu\.be/|youtube\.com/(?:shorts|embed|live)/)([A-Za-z0-9_-]{11})",
        value,
        flags=re.IGNORECASE,
    )

    if match:
        return match.group(1)

    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value

    raise ValueError(
        "Could not extract a valid YouTube video ID from the supplied URL."
    )


def try_youtube_captions(
    video_source: str,
    languages: tuple[str, ...] = ("en",),
) -> str | None:
    """
    Retrieve existing YouTube captions.

    The languages argument supports calls from the integrated API.
    For example:
        ("hi", "en") for Hindi or English captions.
        ("en",) for English captions.
    """

    try:
        video_id = extract_video_id(video_source)

        transcript = YouTubeTranscriptApi().fetch(
            video_id,
            languages=list(languages),
        )

        text = " ".join(
            snippet.text
            for snippet in transcript.snippets
        )

        return text.strip() or None

    except Exception as exc:
        print(
            "YouTube captions unavailable; audio transcription will be used: "
            f"{exc}",
            flush=True,
        )

        return None


def compress_audio_to_mp3(
    file_path: str,
    max_size_mb: int = 24,
) -> str:
    """Convert audio into mono 16 kHz MP3 for Groq upload."""

    audio = AudioSegment.from_file(file_path)

    audio = audio.set_channels(1).set_frame_rate(16000)

    mp3_path = str(Path(file_path).with_suffix("")) + "_compressed.mp3"

    audio.export(
        mp3_path,
        format="mp3",
        bitrate="64k",
    )

    size_mb = os.path.getsize(mp3_path) / (1024 * 1024)

    if size_mb > max_size_mb:
        Path(mp3_path).unlink(missing_ok=True)

        raise ValueError(
            f"Compressed audio is {size_mb:.1f} MB. "
            "Split it into shorter chunks and retry."
        )

    return mp3_path


def transcribe_audio_file(
    file_path: str,
    language: str = "auto",
) -> str:
    """
    Transcribe one audio chunk using Groq Whisper.

    Supported language values:
        auto / None -> automatic language detection
        english / en -> English
        hindi / hi -> Hindi
    """

    source = Path(file_path)

    if not source.is_file():
        raise FileNotFoundError(
            f"Audio chunk not found: {source}"
        )

    size_mb = source.stat().st_size / (1024 * 1024)

    target_path = str(source)
    temporary_path: str | None = None

    if size_mb > 24 or source.suffix.lower() == ".wav":
        target_path = compress_audio_to_mp3(str(source))
        temporary_path = target_path

    language_value = (language or "auto").strip().lower()

    language_codes = {
        "english": "en",
        "en": "en",
        "hindi": "hi",
        "hi": "hi",
    }

    whisper_language = language_codes.get(language_value)

    try:
        with open(target_path, "rb") as audio_file:

            request_arguments = {
                "file": (
                    Path(target_path).name,
                    audio_file.read(),
                ),
                "model": os.getenv(
                    "GROQ_WHISPER_MODEL",
                    "whisper-large-v3-turbo",
                ),
                "response_format": "text",
            }

            # Do not force a language when automatic detection is selected.
            if whisper_language:
                request_arguments["language"] = whisper_language

            response = _get_client().audio.transcriptions.create(
                **request_arguments
            )

        return str(response).strip()

    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)


def transcribe_all(
    chunks: list[str] | str,
    language: str = "auto",
    source_url: str | None = None,
) -> str:
    """
    Transcribe every audio chunk.

    When source_url is provided, captions are tried before Whisper.
    """

    if source_url:
        print(
            "Checking for existing YouTube captions...",
            flush=True,
        )

        captions = try_youtube_captions(source_url)

        if captions:
            print(
                "YouTube captions retrieved successfully.",
                flush=True,
            )

            return captions

        print(
            "No accessible captions; falling back to Groq Whisper.",
            flush=True,
        )

    chunk_list = (
        [chunks]
        if isinstance(chunks, str)
        else list(chunks or [])
    )

    if not chunk_list:
        raise ValueError(
            "No audio chunks were supplied for transcription."
        )

    transcripts: list[str] = []

    for index, chunk_path in enumerate(chunk_list, start=1):

        print(
            f"Transcribing chunk {index}/{len(chunk_list)}...",
            flush=True,
        )

        text = transcribe_audio_file(
            chunk_path,
            language=language,
        )

        if text:
            transcripts.append(text)

    result = "\n\n".join(transcripts).strip()

    if not result:
        raise RuntimeError(
            "Transcription completed but no speech text was returned."
        )

    print(
        "Transcription completed successfully.",
        flush=True,
    )

    return result
