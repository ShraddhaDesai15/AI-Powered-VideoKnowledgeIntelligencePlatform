
"""
English-only title and summary generation for Padho with Pratyush AI.

Input transcript:
    Hindi, English or mixed Hindi-English.

Output:
    English title.
    English study summary.

Features:
- Map-reduce summarization.
- Bounded transcript chunks.
- Limited output tokens.
- Hierarchical summary reduction.
- Local caching to avoid duplicate Groq calls.
- GPT-OSS reasoning configuration.
- Robust response extraction and empty-title fallback.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

CACHE_DIR = PROJECT_ROOT / ".video_learning_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_MODEL = os.getenv(
    "GROQ_SUMMARY_MODEL",
    "openai/gpt-oss-120b"
)

OUTPUT_LANGUAGE = "English"

CHUNK_CHARACTERS = int(
    os.getenv("VIDEO_SUMMARY_CHUNK_CHARS", "5000")
)

CHUNK_OVERLAP = int(
    os.getenv("VIDEO_SUMMARY_OVERLAP_CHARS", "200")
)

MAX_SUMMARY_CHUNKS = int(
    os.getenv("VIDEO_MAX_SUMMARY_CHUNKS", "20")
)

TITLE_OUTPUT_TOKENS = int(
    os.getenv("VIDEO_TITLE_MAX_TOKENS", "256")
)

MAP_OUTPUT_TOKENS = int(
    os.getenv("VIDEO_SUMMARY_MAP_TOKENS", "280")
)

REDUCE_OUTPUT_TOKENS = int(
    os.getenv("VIDEO_SUMMARY_REDUCE_TOKENS", "350")
)

FINAL_OUTPUT_TOKENS = int(
    os.getenv("VIDEO_SUMMARY_FINAL_TOKENS", "650")
)

REDUCE_GROUP_SIZE = 4


# ---------------------------------------------------------
# CACHE
# ---------------------------------------------------------

def _cache_key(task: str, content: str) -> str:
    value = (
        task
        + "\n"
        + OUTPUT_LANGUAGE
        + "\n"
        + content
    )

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def _read_cache(task: str, content: str) -> str | None:
    key = _cache_key(task, content)
    path = CACHE_DIR / f"{key}.txt"

    if not path.is_file():
        return None

    try:
        result = path.read_text(
            encoding="utf-8"
        ).strip()

        if result:
            print(
                f"[CACHE HIT] Reusing English {task}."
            )
            return result

    except OSError as exc:
        print(f"[CACHE WARNING] Could not read cache: {exc}")

    return None


def _write_cache(
    task: str,
    content: str,
    result: str
) -> None:

    key = _cache_key(task, content)
    path = CACHE_DIR / f"{key}.txt"
    temporary_path = path.with_suffix(".tmp")

    try:
        temporary_path.write_text(
            result,
            encoding="utf-8"
        )

        temporary_path.replace(path)

    except OSError as exc:
        print(f"[CACHE WARNING] Could not save cache: {exc}")


# ---------------------------------------------------------
# GROQ LLM
# ---------------------------------------------------------

def _get_llm(max_tokens: int) -> ChatGroq:

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing from the main project's .env file."
        )

    options: dict[str, Any] = {
        "groq_api_key": api_key,
        "model": SUMMARY_MODEL,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "max_retries": 2,
        "timeout": 120,
    }

    # GPT-OSS supports configurable reasoning effort.
    # Use low effort for short educational generation tasks.
    # Suppress the separate reasoning field; only final text is needed.
    if SUMMARY_MODEL.lower().startswith("openai/gpt-oss"):

        options["reasoning_effort"] = "low"

        options["model_kwargs"] = {
            "include_reasoning": False
        }

    return ChatGroq(**options)


# ---------------------------------------------------------
# RESPONSE EXTRACTION
# ---------------------------------------------------------

def _extract_visible_text(content: Any) -> str:
    """
    Extract user-facing text from a LangChain/Groq response.

    Reasoning-only content is deliberately not used as the answer.
    """

    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):

        text_parts: list[str] = []

        for item in content:

            if isinstance(item, str):
                if item.strip():
                    text_parts.append(item.strip())
                continue

            if isinstance(item, dict):

                item_type = str(
                    item.get("type", "")
                ).lower()

                if item_type in {
                    "reasoning",
                    "thinking",
                    "reasoning_content"
                }:
                    continue

                text_value = item.get("text")

                if isinstance(text_value, str) and text_value.strip():
                    text_parts.append(text_value.strip())

        return "\n".join(text_parts).strip()

    return str(content).strip()


# ---------------------------------------------------------
# MODEL INVOCATION AND USAGE REPORTING
# ---------------------------------------------------------

def _invoke_llm(
    prompt: ChatPromptTemplate,
    llm: ChatGroq,
    values: dict,
    stage_name: str
) -> str:

    messages = prompt.format_messages(
        **values
    )

    response = llm.invoke(messages)

    metadata = (
        getattr(response, "response_metadata", {})
        or {}
    )

    usage = metadata.get("token_usage", {})

    if usage:

        print(
            f"[USAGE] {stage_name}: "
            f"input={usage.get('prompt_tokens', '?')}, "
            f"output={usage.get('completion_tokens', '?')}, "
            f"total={usage.get('total_tokens', '?')}"
        )

    else:

        usage_metadata = (
            getattr(response, "usage_metadata", {})
            or {}
        )

        if usage_metadata:

            print(
                f"[USAGE] {stage_name}: "
                f"input={usage_metadata.get('input_tokens', '?')}, "
                f"output={usage_metadata.get('output_tokens', '?')}, "
                f"total={usage_metadata.get('total_tokens', '?')}"
            )

        else:

            print(
                f"[USAGE] {stage_name}: token metadata unavailable."
            )

    content = getattr(
        response,
        "content",
        response
    )

    result = _extract_visible_text(content)

    if not result:

        finish_reason = (
            metadata.get("finish_reason")
            or metadata.get("stop_reason")
            or "unknown"
        )

        raise RuntimeError(
            f"{stage_name} returned no visible text. "
            f"Finish reason: {finish_reason}. "
            "Check the model output limit and Groq response configuration."
        )

    return result


# ---------------------------------------------------------
# ENGLISH-ONLY LANGUAGE INSTRUCTION
# ---------------------------------------------------------

ENGLISH_INSTRUCTION = """
IMPORTANT OUTPUT LANGUAGE REQUIREMENT:

The final response MUST be written entirely in clear English.

The source transcript may be Hindi, English, Hinglish or a mixture
of languages.

Understand the original meaning accurately and express the
information in English.

Translate Hindi explanations into English instead of writing
Hindi script or Hinglish in the summary.

Preserve important technical terms, names, formulas and examples.

Do not translate proper nouns unnecessarily.

Never change the meaning of the speaker's explanation.
"""


# ---------------------------------------------------------
# TRANSCRIPT CHUNKING
# ---------------------------------------------------------

def _chunks(
    text: str,
    max_chars: int = CHUNK_CHARACTERS,
    overlap: int = CHUNK_OVERLAP
) -> list[str]:

    text = (text or "").strip()

    if not text:
        raise ValueError(
            "Transcript is empty. Nothing to summarize."
        )

    if max_chars < 1000:
        raise ValueError(
            "Summary chunk size must be at least 1000 characters."
        )

    if overlap < 0 or overlap >= max_chars // 2:
        raise ValueError(
            "Invalid summary overlap configuration."
        )

    parts: list[str] = []
    start = 0

    while start < len(text):

        end = min(
            len(text),
            start + max_chars
        )

        if end < len(text):

            boundary = text.rfind(
                " ",
                start + max_chars // 2,
                end
            )

            if boundary > start:
                end = boundary

        section = text[start:end].strip()

        if section:
            parts.append(section)

        if end >= len(text):
            break

        start = max(
            start + 1,
            end - overlap
        )

    if len(parts) > MAX_SUMMARY_CHUNKS:

        raise ValueError(
            f"This transcript requires {len(parts)} sections. "
            f"The configured maximum is {MAX_SUMMARY_CHUNKS}. "
            "No summary generation was started. "
            "Increase VIDEO_MAX_SUMMARY_CHUNKS in .env "
            "only when you are comfortable with the additional usage."
        )

    return parts


# ---------------------------------------------------------
# ENGLISH VIDEO TITLE
# ---------------------------------------------------------

def generate_title(
    transcript_text: str,
    output_language: str = "en"
) -> str:
    """
    Generate an English title regardless of transcript language.
    """

    if output_language.lower() not in {"en", "english"}:

        raise ValueError(
            "The application generates titles in English only."
        )

    text = (transcript_text or "").strip()

    if not text:
        return "Video Learning Notes"

    sample = text[:2500]

    if len(text) > 3500:

        sample += (
            "\n\n[Middle of transcript omitted for title generation.]\n\n"
            + text[-1000:]
        )

    cached = _read_cache(
        "english_title",
        sample
    )

    if cached:
        return cached

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Create a concise, accurate educational video title. "
            "Return the title in English only, using no more than "
            "10 words. The transcript may be Hindi or English. "
            "Translate the topic into English when necessary. "
            "Do not invent a topic. Return only the title."
        ),
        (
            "human",
            "Transcript excerpt:\n{transcript}"
        )
    ])

    try:

        result = _invoke_llm(
            prompt,
            _get_llm(
                max_tokens=TITLE_OUTPUT_TOKENS
            ),
            {
                "transcript": sample
            },
            "English title"
        )

    except RuntimeError as exc:

        # Do not let an empty title response stop the entire pipeline.
        # Do not cache the generic fallback as a model-generated result.
        if "returned no visible text" not in str(exc):
            raise

        print(
            "[WARNING] The model did not return a visible title. "
            "Using a generic fallback title."
        )

        return "Educational Video Study Notes"

    result = result.strip().strip('"').strip("'").strip()

    if not result:
        return "Educational Video Study Notes"

    _write_cache(
        "english_title",
        sample,
        result
    )

    return result


# ---------------------------------------------------------
# SUMMARIZE ONE TRANSCRIPT SECTION IN ENGLISH
# ---------------------------------------------------------

def _summarize_section(
    section: str,
    index: int,
    total: int
) -> str:

    cached = _read_cache(
        f"english_map_{index}",
        section
    )

    if cached:
        return cached

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an educational video summarization assistant. "
            "The transcript section may be spoken in Hindi, English "
            "or mixed Hindi-English. Understand the original meaning "
            "and summarize it in ENGLISH ONLY. "
            "Translate Hindi explanations into English. "
            "Preserve important concepts, definitions, examples, "
            "steps, formulas and caveats. "
            "Do not invent information or introduce outside facts. "
            "Write approximately 150 to 220 words.\n\n"
            + ENGLISH_INSTRUCTION
        ),
        (
            "human",
            "Transcript section {index} of {total}:\n{transcript}"
        )
    ])

    result = _invoke_llm(
        prompt,
        _get_llm(MAP_OUTPUT_TOKENS),
        {
            "index": index,
            "total": total,
            "transcript": section,
        },
        f"English summary section {index}/{total}"
    )

    _write_cache(
        f"english_map_{index}",
        section,
        result
    )

    return result


# ---------------------------------------------------------
# REDUCE PARTIAL SUMMARIES
# ---------------------------------------------------------

def _combine_group(
    summaries: list[str],
    level: int,
    group_index: int
) -> str:

    combined_input = "\n\n".join(
        f"SECTION {i + 1}\n{summary}"
        for i, summary in enumerate(summaries)
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Combine the supplied educational summaries into one "
            "coherent English summary. All output MUST be in English. "
            "Remove repetition, preserve the important explanations "
            "and maintain the original meaning. Do not invent facts. "
            "Keep the result concise.\n\n"
            + ENGLISH_INSTRUCTION
        ),
        (
            "human",
            "Summaries to combine:\n{summaries}"
        )
    ])

    return _invoke_llm(
        prompt,
        _get_llm(REDUCE_OUTPUT_TOKENS),
        {
            "summaries": combined_input
        },
        f"English reduction level {level}, group {group_index}"
    )


# ---------------------------------------------------------
# FINAL ENGLISH SUMMARY
# ---------------------------------------------------------

def summarize(
    transcript_text: str,
    output_language: str = "en"
) -> str:
    """
    Generate complete English study notes from a Hindi/English
    or multilingual transcript.

    The source language does not determine the output language.
    English is always used.
    """

    if output_language.lower() not in {"en", "english"}:

        raise ValueError(
            "The application generates summaries in English only."
        )

    text = (transcript_text or "").strip()

    if not text:
        raise ValueError(
            "Transcript is empty."
        )

    # ---------------------------------------------
    # CHECK FINAL SUMMARY CACHE
    # ---------------------------------------------

    cached = _read_cache(
        "english_final_summary",
        text
    )

    if cached:
        return cached

    # ---------------------------------------------
    # SPLIT THE FULL TRANSCRIPT
    # ---------------------------------------------

    sections = _chunks(text)

    print(
        f"Transcript divided into {len(sections)} sections."
    )

    print(
        "Summary output language: English"
    )

    # ---------------------------------------------
    # MAP: SUMMARIZE EVERY SECTION
    # ---------------------------------------------

    partial_summaries: list[str] = []

    for index, section in enumerate(
        sections,
        start=1
    ):

        print(
            f"\nSummarizing section {index}/{len(sections)}..."
        )

        partial = _summarize_section(
            section,
            index,
            len(sections)
        )

        partial_summaries.append(partial)

    # ---------------------------------------------
    # HIERARCHICAL REDUCE
    # ---------------------------------------------

    current = partial_summaries
    level = 1

    while len(current) > REDUCE_GROUP_SIZE:

        print(
            f"\nReducing {len(current)} summaries..."
        )

        next_level: list[str] = []

        for start in range(
            0,
            len(current),
            REDUCE_GROUP_SIZE
        ):

            group = current[
                start:start + REDUCE_GROUP_SIZE
            ]

            reduced = _combine_group(
                group,
                level,
                len(next_level) + 1
            )

            next_level.append(reduced)

        current = next_level
        level += 1

    # ---------------------------------------------
    # GENERATE FINAL STUDY NOTES
    # ---------------------------------------------

    final_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert educational study-note writer. "
            "Prepare detailed but concise English study notes using "
            "only the supplied partial summaries. "
            "The original video may have been spoken in Hindi or English. "
            "The final answer MUST be entirely in English. "
            "Translate all important Hindi explanations into English. "
            "Do not introduce outside facts. "
            "Remove repetition while preserving all major concepts.\n\n"
            + ENGLISH_INSTRUCTION
        ),
        (
            "human",
            "Create the final video study notes with these sections:\n\n"
            "1. Video Overview / Main Theme\n"
            "2. Important Concepts Explained\n"
            "3. Detailed Explanations and Examples\n"
            "4. Important Terms and Definitions\n"
            "5. Quick Revision Points\n\n"
            "Partial summaries:\n{summaries}"
        )
    ])

    result = _invoke_llm(
        final_prompt,
        _get_llm(FINAL_OUTPUT_TOKENS),
        {
            "summaries": "\n\n".join(current)
        },
        "Final English study summary"
    )

    # ---------------------------------------------
    # SAVE FINAL SUMMARY
    # ---------------------------------------------

    _write_cache(
        "english_final_summary",
        text,
        result
    )

    print(
        "\nEnglish summary generated successfully."
    )

    return result
