
"""Score quiz submissions and report strengths and revision areas."""

from __future__ import annotations


def _normalise(value: str) -> str:
    """Normalize answers for case-insensitive comparison."""

    return " ".join(
        str(value or "").strip().casefold().split()
    )


def assess_answers(
    quiz: list[dict],
    answers: dict[str, str] | list[dict],
) -> dict:
    """
    Evaluate quiz answers and return the learner's results.

    Supported answer formats:

    1. Dictionary:
       {
           "question_id": "selected_option"
       }

    2. List:
       [
           {
               "question_id": "question_id",
               "answer": "selected_option"
           }
       ]

    Returns:
    - score
    - correct
    - total
    - message
    - strong_concepts
    - needs_revision
    - results
    """

    if not isinstance(quiz, list) or not quiz:
        raise ValueError(
            "No valid quiz questions were provided for assessment."
        )

    # -----------------------------------------------------
    # CONVERT SUBMITTED ANSWERS INTO A DICTIONARY
    # -----------------------------------------------------

    if isinstance(answers, list):

        answer_map = {
            str(item.get("question_id", "")): str(
                item.get("answer", "")
            )
            for item in answers
            if isinstance(item, dict)
        }

    elif isinstance(answers, dict):

        answer_map = {
            str(key): str(value)
            for key, value in answers.items()
        }

    else:
        raise ValueError(
            "Answers must be an object or a list of answer objects."
        )

    # -----------------------------------------------------
    # INITIALIZE ASSESSMENT VARIABLES
    # -----------------------------------------------------

    results: list[dict] = []

    concept_scores: dict[str, list[int]] = {}

    correct_count = 0

    # -----------------------------------------------------
    # CHECK EVERY QUESTION
    # -----------------------------------------------------

    for index, question in enumerate(quiz, start=1):

        if not isinstance(question, dict):
            continue

        question_id = str(
            question.get("id", index)
        )

        selected = answer_map.get(
            question_id,
            "",
        )

        correct = str(
            question.get("correct_answer", "")
        )

        # Compare selected and correct answers.
        is_correct = (
            bool(selected.strip())
            and _normalise(selected) == _normalise(correct)
        )

        if is_correct:
            correct_count += 1

        # Identify the concept tested by this question.
        concept = str(
            question.get("concept")
            or "General understanding"
        )

        concept_scores.setdefault(
            concept,
            [],
        ).append(
            1 if is_correct else 0
        )

        # Store detailed feedback for this question.
        results.append({
            "question_id": question_id,
            "question": question.get("question", ""),
            "selected_answer": selected,
            "correct_answer": correct,
            "is_correct": is_correct,
            "explanation": question.get("explanation", ""),
            "concept": concept,
        })

    # -----------------------------------------------------
    # CALCULATE FINAL SCORE
    # -----------------------------------------------------

    total = len(results)

    if total == 0:
        raise ValueError(
            "No valid questions were available for assessment."
        )

    score = round(
        correct_count * 100 / total
    )

    # -----------------------------------------------------
    # IDENTIFY STRONG AND WEAK CONCEPTS
    # -----------------------------------------------------

    strong_concepts: list[str] = []

    weak_concepts: list[str] = []

    for concept, values in concept_scores.items():

        concept_percentage = (
            sum(values) / len(values)
        )

        if concept_percentage >= 0.7:
            strong_concepts.append(concept)

        else:
            weak_concepts.append(concept)

    # -----------------------------------------------------
    # PROVIDE PERSONALIZED PERFORMANCE FEEDBACK
    # -----------------------------------------------------

    if score >= 85:

        message = (
            "Excellent work. You have a strong understanding "
            "of the tested concepts."
        )

    elif score >= 60:

        message = (
            "Good effort. Review the explanations for "
            "the questions you missed."
        )

    else:

        message = (
            "Review the video summary and revisit the concepts "
            "listed below, then try again."
        )

    # -----------------------------------------------------
    # RETURN COMPLETE ASSESSMENT
    # -----------------------------------------------------

    return {
        "score": score,
        "correct": correct_count,
        "total": total,
        "message": message,
        "strong_concepts": strong_concepts,
        "needs_revision": weak_concepts,
        "results": results,
    }
