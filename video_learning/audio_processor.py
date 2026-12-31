
"""
Audio processing for the individual Video Learning Assistant.

Supports:
1. Downloading audio from YouTube.
2. Converting audio to WAV.
3. Splitting audio into chunks.
4. Cleaning up temporary audio files.

This module is independent of the Playlist Analysis Qdrant index.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from uuid import uuid4

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOWNLOAD_DIR = PROJECT_ROOT / "downloads" / "video_learning"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# FIND FFMPEG AND FFPROBE
# ---------------------------------------------------------

def find_ffmpeg() -> tuple[Path | None, Path | None]:
    """
    Locate ffmpeg.exe and ffprobe.exe.

    Checks:
    1. FFMPEG_PATH environment variable.
    2. Windows installation path used in this project.
    3. System PATH.
    """

    candidates: list[Path] = []

    configured_path = os.getenv("FFMPEG_PATH")

    if configured_path:
        configured = Path(configured_path).expanduser()

        if configured.is_file():
            candidates.append(configured.parent)

        elif configured.is_dir():
            candidates.append(configured)

    # Previously installed FFmpeg location in this project.
    candidates.append(
        Path(
            r"C:\ffmpeg\ffmpeg-9.1-essentials_build\bin"
        )
    )

    # Also search the current Windows PATH.
    system_ffmpeg = shutil.which("ffmpeg")

    if system_ffmpeg:
        candidates.append(Path(system_ffmpeg).parent)

    for directory in candidates:

        ffmpeg_exe = directory / "ffmpeg.exe"
        ffprobe_exe = directory / "ffprobe.exe"

        # Windows executable paths.
        if ffmpeg_exe.is_file() and ffprobe_exe.is_file():
            return ffmpeg_exe, ffprobe_exe

        # Allow non-Windows executable names too.
        ffmpeg_exe = directory / "ffmpeg"
        ffprobe_exe = directory / "ffprobe"

        if ffmpeg_exe.is_file() and ffprobe_exe.is_file():
            return ffmpeg_exe, ffprobe_exe

    # Final fallback using system PATH.
    ffmpeg_found = shutil.which("ffmpeg")
    ffprobe_found = shutil.which("ffprobe")

    if ffmpeg_found and ffprobe_found:
        return Path(ffmpeg_found), Path(ffprobe_found)

    return None, None

FFMPEG_EXE, FFPROBE_EXE = find_ffmpeg()

FFMPEG_DIR: Path | None = None

if FFMPEG_EXE and FFPROBE_EXE:

    FFMPEG_DIR = FFMPEG_EXE.parent

    # Make both utilities visible to child processes and Pydub.
    existing_path = os.environ.get("PATH", "")

    os.environ["PATH"] = (
        str(FFMPEG_DIR)
        + os.pathsep
        + existing_path
    )

    print(f"FFmpeg found: {FFMPEG_EXE}")
    print(f"FFprobe found: {FFPROBE_EXE}")

else:

    print(
        "WARNING: FFmpeg and/or FFprobe were not found. "
        "Audio downloading and conversion may fail."
    )

# Import Pydub after updating PATH so it can discover FFmpeg.
import yt_dlp
from pydub import AudioSegment

if FFMPEG_EXE:
    AudioSegment.converter = str(FFMPEG_EXE)

# ---------------------------------------------------------
# VERIFY FFMPEG
# ---------------------------------------------------------

def verify_ffmpeg() -> None:
    """Ensure FFmpeg and FFprobe are available before processing."""

    if not FFMPEG_EXE or not FFPROBE_EXE:

        raise RuntimeError(
            "FFmpeg or FFprobe was not found. "
            "Check that both ffmpeg.exe and ffprobe.exe "
            "exist in C:\\ffmpeg\\ffmpeg-9.1-essentials_build\\bin "
            "or configure the FFMPEG_PATH environment variable."
        )

    if not FFMPEG_EXE.is_file() or not FFPROBE_EXE.is_file():

        raise RuntimeError(
            "Configured FFmpeg or FFprobe executable does not exist."
        )

# ---------------------------------------------------------
# EXTRACT YOUTUBE VIDEO ID
# ---------------------------------------------------------

def extract_video_id(url: str) -> str:
    """Extract the 11-character ID from common YouTube URLs."""

    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please enter a YouTube URL.")

    value = url.strip()

    patterns = [
        r"(?:youtube\.com/watch\?(?:[^#]*&)?v=)([A-Za-z0-9_-]{11})",
        r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
        r"youtube\.com/(?:shorts|embed|live)/([A-Za-z0-9_-]{11})",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            value,
            flags=re.IGNORECASE
        )

        if match:
            return match.group(1)

    # Also allow a raw video ID.
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value

    raise ValueError(
        "Invalid YouTube URL or video ID."
    )

# ---------------------------------------------------------
# DOWNLOAD YOUTUBE AUDIO
# ---------------------------------------------------------

def download_youtube_audio(url: str) -> str:
    """
    Download audio from YouTube and convert it to WAV.

    Explicitly passes the FFmpeg directory to yt-dlp.
    """

    verify_ffmpeg()

    video_id = extract_video_id(url)

    job_id = uuid4().hex[:10]

    output_template = str(
        DOWNLOAD_DIR / f"{video_id}_{job_id}.%(ext)s"
    )

    ydl_options = {
        "format": "bestaudio/best",

        "outtmpl": output_template,

        "noplaylist": True,

        "quiet": True,

        "no_warnings": True,

        "socket_timeout": 30,

        "retries": 3,

        "fragment_retries": 3,

        # IMPORTANT:
        # Tell yt-dlp exactly where FFmpeg and FFprobe are.
        "ffmpeg_location": str(FFMPEG_DIR),

        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
    }

    try:

        print("Starting YouTube audio download...")

        with yt_dlp.YoutubeDL(ydl_options) as downloader:

            downloader.extract_info(
                url,
                download=True
            )

        # Find the actual post-processed WAV file.
        candidates = list(
            DOWNLOAD_DIR.glob(
                f"{video_id}_{job_id}*.wav"
            )
        )

        if not candidates:

            raise FileNotFoundError(
                "Audio conversion finished, but the WAV file "
                "could not be located."
            )

        wav_path = max(
            candidates,
            key=lambda path: path.stat().st_mtime
        )

        print("Audio downloaded successfully.")
        print(f"WAV file: {wav_path}")

        return str(wav_path)

    except Exception as exc:

        raise RuntimeError(
            "YouTube audio download or conversion failed. "
            f"Details: {exc}"
        ) from exc

# ---------------------------------------------------------
# CONVERT LOCAL MEDIA TO WAV
# ---------------------------------------------------------

def convert_to_wav(input_path: str) -> str:
    """Convert a local audio/video file to mono 16 kHz WAV."""

    verify_ffmpeg()

    source = Path(input_path).expanduser().resolve()

    if not source.is_file():
        raise FileNotFoundError(
            f"Input file does not exist: {source}"
        )

    output_path = source.with_name(
        f"{source.stem}_converted.wav"
    )

    try:

        audio = AudioSegment.from_file(str(source))

        audio = audio.set_channels(1)
        audio = audio.set_frame_rate(16000)

        audio.export(
            str(output_path),
            format="wav"
        )

    except Exception as exc:

        raise RuntimeError(
            f"Could not convert media to WAV: {exc}"
        ) from exc

    return str(output_path)

# ---------------------------------------------------------
# CHUNK AUDIO
# ---------------------------------------------------------

def chunk_audio(
    wav_path: str,
    chunk_minutes: int = 10
) -> list[str]:
    """Split WAV audio into smaller WAV chunks."""

    path = Path(wav_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"WAV file does not exist: {path}"
        )

    if not 1 <= chunk_minutes <= 20:
        raise ValueError(
            "chunk_minutes must be between 1 and 20."
        )

    audio = AudioSegment.from_file(
        str(path),
        format="wav"
    )

    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    chunk_ms = chunk_minutes * 60 * 1000

    chunks: list[str] = []

    for index, start_ms in enumerate(
        range(0, len(audio), chunk_ms)
    ):

        chunk = audio[start_ms:start_ms + chunk_ms]

        chunk_path = path.with_name(
            f"{path.stem}_chunk_{index}.wav"
        )

        chunk.export(
            str(chunk_path),
            format="wav"
        )

        chunks.append(str(chunk_path))

    return chunks

# ---------------------------------------------------------
# MAIN PROCESS INPUT
# ---------------------------------------------------------

def process_input(source: str) -> list[str]:
    """
    Process a YouTube URL or local media file.

    Returns WAV chunk paths for the transcription module.
    """

    if not isinstance(source, str) or not source.strip():
        raise ValueError(
            "Please provide a YouTube URL or local file path."
        )

    value = source.strip()

    if value.lower().startswith(("http://", "https://")):

        extract_video_id(value)

        print("Detected YouTube URL.")

        wav_path = download_youtube_audio(value)

    else:

        print("Detected local media file.")

        wav_path = convert_to_wav(value)

    print("Splitting audio into chunks...")

    chunks = chunk_audio(wav_path)

    print(
        f"Audio ready: {len(chunks)} chunk(s) created."
    )

    return chunks

# ---------------------------------------------------------
# CLEANUP TEMPORARY FILES
# ---------------------------------------------------------

def cleanup_audio(chunks: list[str] | None) -> None:
    """Remove generated WAV chunks and their parent WAV file."""

    if not chunks:
        return

    parent_wavs: set[Path] = set()

    for chunk_name in chunks:

        chunk_path = Path(chunk_name)

        match = re.match(
            r"^(.*)_chunk_\d+\.wav$",
            chunk_path.name,
            flags=re.IGNORECASE
        )

        if match:

            parent_wavs.add(
                chunk_path.with_name(
                    match.group(1) + ".wav"
                )
            )

        try:
            chunk_path.unlink(missing_ok=True)

        except OSError as exc:

            print(
                f"Warning: could not delete {chunk_path}: {exc}"
            )

    for wav_path in parent_wavs:

        try:
            wav_path.unlink(missing_ok=True)

        except OSError as exc:

            print(
                f"Warning: could not delete {wav_path}: {exc}"
            )