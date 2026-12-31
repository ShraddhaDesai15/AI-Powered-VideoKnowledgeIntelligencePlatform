"""Generate transcript-grounded multiple-choice quizzes in English."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Keep the input small enough for the Groq token-per-minute allowance.
MAX_TRANSCRIPT_CHARS = 8000
TRANSCRIPT_SEGMENTS = 6

# Bound completion tokens according to the requested quiz size.
OUTPUT_TOKEN_LIMITS = {
    5: 1300,
    7: 1750,
    10: 2300,
}


def _get_llm(max_tokens: int) -> ChatGroq:
    """Create the Groq model with an explicit output-token limit."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing from the main project's .env file."
        )

    return ChatGroq(
        groq_api_key=api_key,
        model=os.getenv("GROQ_QUIZ_MODEL", "openai/gpt-oss-120b"),
        temperature=0.2,
        max_tokens=max_tokens,
    )


def _sample_transcript(
    transcript: str,
    max_chars: int = MAX_TRANSCRIPT_CHARS,
    segment_count: int = TRANSCRIPT_SEGMENTS,
) -> str:
    """
    Select evenly distributed transcript sections.

    This preserves coverage across the beginning, middle and end
    without sending the entire transcript to the model.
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


def _parse_json(text: str) -> dict:
    """Parse JSON even when the model adds Markdown code fences."""

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )

    try:
        payload = json.loads(cleaned)

    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start < 0 or end <= start:
            raise ValueError(
                "The quiz model did not return valid JSON. "
                "Please generate the quiz again."
            )

        payload = json.loads(cleaned[start:end + 1])

    if not isinstance(payload, dict):
        raise ValueError(
            "The quiz model returned an unexpected response format."
        )

    return payload


def generate_quiz(
    transcript: str,
    num_questions: int = 5,
    difficulty: str = "medium",
) -> list[dict]:
    """Create English MCQs grounded exclusively in the video transcript."""

    if not transcript or not transcript.strip():
        raise ValueError("Analyze a video before generating a quiz.")

    count = max(3, min(int(num_questions), 10))

    difficulty = (
        difficulty.lower()
        if difficulty.lower() in {"easy", "medium", "hard"}
        else "medium"
    )

    sample = _sample_transcript(transcript)

    max_output_tokens = OUTPUT_TOKEN_LIMITS.get(
        count,
        2300,
    )

    prompt = f"""Create exactly {count} {difficulty}-difficulty
multiple-choice questions from the video transcript below.

IMPORTANT LANGUAGE REQUIREMENT:
- Write EVERY question in English only.
- Write ALL four options in English only.
- Write the correct answer in English only.
- Write explanations in English only.
- Write concept labels in English only.
- The transcript may be in Hindi, English, or another language.
- Understand the transcript's meaning and express the questions
  naturally in English.
- Never copy Hindi sentences or Hindi script into the quiz.
- Standard technical terms, programming keywords and code
  identifiers may remain unchanged where appropriate.

Return ONLY valid JSON in this exact schema:

{{
  "questions": [
    {{
      "question": "Question written in English",
      "options": [
        "A. First option",
        "B. Second option",
        "C. Third option",
        "D. Fourth option"
      ],
      "correct_answer": "A. First option",
      "explanation": "English explanation supported by the transcript.",
      "concept": "Short English topic label"
    }}
  ]
}}

Rules:
- Generate exactly {count} questions.
- Every question must be supported by the transcript.
- Each question must have exactly four distinct options.
- Exactly one option must be correct.
- correct_answer must exactly match one of the options.
- Distractors should be plausible but not misleading.
- Explanations must justify the correct answer using transcript evidence.
- Questions should test meaningful understanding, not just random facts.
- Cover different topics from the video where possible.
- Match the requested difficulty.
- Keep questions, options and explanations concise.
- Do not introduce outside knowledge.
- Do not invent concepts or examples absent from the transcript.

TRANSCRIPT:

{sample}
"""

    response = _get_llm(
        max_tokens=max_output_tokens,
    ).invoke([
        SystemMessage(
            content=(
                "You are an expert educational quiz generator. "
                "The learner-facing quiz must be entirely in English, "
                "regardless of the transcript language. "
                "Follow the JSON schema exactly. "
                "Use only the supplied transcript as evidence. "
                "Keep the response concise."
            )
        ),
        HumanMessage(content=prompt),
    ])

    content = response.content

    if isinstance(content, list):
        content = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
        )

    payload = _parse_json(str(content))
    raw_questions = payload.get("questions", [])

    if not isinstance(raw_questions, list) or len(raw_questions) < 3:
        raise ValueError(
            "The model returned too few quiz questions. Please try again."
        )

    questions: list[dict] = []

    for raw in raw_questions[:count]:
        if not isinstance(raw, dict):
            continue

        options = raw.get("options", [])
        correct = str(raw.get("correct_answer", "")).strip()
        question_text = str(raw.get("question", "")).strip()
        explanation = str(raw.get("explanation", "")).strip()
        concept = str(
            raw.get("concept", "General understanding")
        ).strip()

        if (
            not question_text
            or not explanation
            or not concept
            or not isinstance(options, list)
            or len(options) != 4
        ):
            continue

        options = [
            str(option).strip()
            for option in options
        ]

        if (
            len({option.casefold() for option in options}) != 4
            or correct not in options
            or any(not option for option in options)
        ):
            continue

        # Reject Hindi-script output rather than showing a
        # mixed-language quiz to the learner.
        learner_text = " ".join([
            question_text,
            *options,
            correct,
            explanation,
            concept,
        ])

        if re.search(r"[\u0900-\u097F]", learner_text):
            continue

        questions.append({
            "id": uuid4().hex[:12],
            "type": "multiple_choice",
            "question": question_text,
            "options": options,
            "correct_answer": correct,
            "explanation": explanation,
            "concept": concept,
        })

    if len(questions) < 3:
        raise ValueError(
            "The generated quiz did not meet the English-language "
            "and validation requirements. Please generate it again."
        )

    if len(questions) != count:
        raise ValueError(
            f"Only {len(questions)} valid English questions were generated "
            f"out of {count}. Please generate the quiz again."
        )

    return questions