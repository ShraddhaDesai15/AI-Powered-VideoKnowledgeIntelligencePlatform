"""Extract learning-oriented action items, decisions and open questions."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

MAX_TRANSCRIPT_CHARS = 8000
TRANSCRIPT_SEGMENTS = 6
MAX_OUTPUT_TOKENS = 1200


def _get_llm() -> ChatGroq:
    """Create the Groq model with a bounded output-token limit."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing from the main project's .env file."
        )

    return ChatGroq(
        groq_api_key=api_key,
        model=os.getenv(
            "GROQ_EXTRACT_MODEL",
            "openai/gpt-oss-120b",
        ),
        temperature=0.1,
        max_tokens=MAX_OUTPUT_TOKENS,
    )


def _sample_transcript(
    transcript: str,
    max_chars: int = MAX_TRANSCRIPT_CHARS,
    segment_count: int = TRANSCRIPT_SEGMENTS,
) -> str:
    """
    Select evenly distributed transcript sections.

    This keeps the beginning, middle and end represented without
    sending the entire transcript to the AI provider.
    """

    text = (transcript or "").strip()

    if len(text) <= max_chars:
        return text

    separator = "\n\n[Transcript section omitted]\n\n"

    available_chars = max_chars - (
        (segment_count - 1) * len(separator)
    )

    section_size = max(1, available_chars // segment_count)

    last_start = max(0, len(text) - section_size)

    sections: list[str] = []

    for index in range(segment_count):
        if segment_count == 1:
            start = 0
        else:
            start = round(
                index * last_start / (segment_count - 1)
            )

        # Move the beginning to a nearby word boundary.
        if start > 0:
            boundary = text.find(
                " ",
                start,
                min(start + 150, len(text)),
            )

            if boundary != -1:
                start = boundary + 1

        end = min(
            len(text),
            start + section_size,
        )

        section = text[start:end].strip()

        if section:
            sections.append(section)

    sampled_text = separator.join(sections)

    return sampled_text[:max_chars]


def _parse_json_response(response: str) -> dict:
    """Parse JSON returned by the model."""

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response.strip(),
        flags=re.IGNORECASE,
    )

    try:
        data = json.loads(cleaned)

    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start < 0 or end <= start:
            raise ValueError(
                "Could not parse transcript insights returned by the model."
            )

        data = json.loads(cleaned[start:end + 1])

    if not isinstance(data, dict):
        raise ValueError(
            "The insight model returned an unexpected response format."
        )

    return data


def _extract(transcript: str, instruction: str) -> str:
    """Extract one category of information from a transcript."""

    if not transcript or not transcript.strip():
        return "No transcript available."

    text = _sample_transcript(transcript)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Analyze the educational video transcript. "
            "Use only information explicitly supported by the transcript. "
            "Do not invent owners, deadlines, decisions, or questions. "
            "Keep the result concise. "
            "If the requested information is absent, say so clearly."
        ),
        (
            "human",
            "Task: {instruction}\n\nTranscript:\n{transcript}"
        ),
    ])

    chain = prompt | _get_llm() | StrOutputParser()

    return chain.invoke({
        "instruction": instruction,
        "transcript": text,
    }).strip()


def extract_action_items(transcript: str) -> str:
    """Extract practical tasks and recommendations."""

    return _extract(
        transcript,
        (
            "Extract practical tasks, steps, exercises, or recommendations "
            "the viewer can act on. Keep the list concise. If none are "
            "present, write 'No clear action items found.'"
        ),
    )


def extract_key_decisions(transcript: str) -> str:
    """Extract the main conclusions and viewpoints."""

    return _extract(
        transcript,
        (
            "List the main conclusions, decisions, claims, or important "
            "viewpoints made by the speaker. Do not label ordinary "
            "explanations as decisions. Keep the list concise. If none "
            "are present, write 'No explicit key decisions found.'"
        ),
    )


def extract_questions(transcript: str) -> str:
    """Extract explicitly unresolved questions."""

    return _extract(
        transcript,
        (
            "Extract questions that the speaker raises and leaves open, "
            "or topics explicitly identified for further investigation. "
            "Do not invent questions. Keep the list concise. If none "
            "are present, write 'No open questions found.'"
        ),
    )


def extract_video_insights(transcript: str) -> dict:
    """
    Extract action items, key conclusions and open questions
    together in one model call.

    This is the function required by the Video Analysis API.
    """

    if not transcript or not transcript.strip():
        return {
            "action_items": "No transcript available.",
            "key_decisions": "No transcript available.",
            "open_questions": "No transcript available.",
        }

    text = _sample_transcript(transcript)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You analyze educational video transcripts. "
            "Use only explicit transcript evidence. "
            "Do not invent tasks, owners, deadlines, decisions, "
            "or open questions. "
            "Return only valid JSON with string fields "
            "action_items, key_decisions, open_questions. "
            "Keep each field concise, with no more than a few bullets. "
            "If a category is absent, state that clearly."
        ),
        (
            "human",
            "Analyze this transcript and return JSON with:\n"
            "- action_items: concise bullet list of practical steps "
            "or recommendations\n"
            "- key_decisions: concise bullet list of conclusions "
            "or viewpoints\n"
            "- open_questions: explicitly unresolved questions "
            "or follow-up topics\n\n"
            "Transcript:\n{transcript}"
        ),
    ])

    chain = prompt | _get_llm() | StrOutputParser()

    response = chain.invoke({
        "transcript": text,
    })

    data = _parse_json_response(response)

    return {
        "action_items": str(
            data.get(
                "action_items",
                "No clear action items found.",
            )
        ),
        "key_decisions": str(
            data.get(
                "key_decisions",
                "No explicit key decisions found.",
            )
        ),
        "open_questions": str(
            data.get(
                "open_questions",
                "No open questions found.",
            )
        ),
    }