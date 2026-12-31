
"""
Multilingual video test with English-only summary.

Spoken language:
    auto / hi / en

Generated title and summary:
    English only.

Run from the main ytscraper project directory.
"""

from __future__ import annotations

import argparse
import sys

from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------
# ARGUMENTS
# ---------------------------------------------------------

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Test Hindi/English YouTube transcription "
            "and English video summarization."
        )
    )

    parser.add_argument(
        "url",
        help="Public YouTube video URL"
    )

    parser.add_argument(
        "--language",
        choices=["auto", "hi", "en"],
        default="auto",
        help=(
            "Spoken video language: auto, hi (Hindi), "
            "or en (English). Default: auto."
        )
    )

    parser.add_argument(
        "--question",
        default=None,
        help="Optional question about the selected video."
    )

    parser.add_argument(
        "--force-audio",
        action="store_true",
        help="Skip YouTube captions and use Whisper."
    )

    parser.add_argument(
        "--transcription-only",
        action="store_true",
        help="Only transcribe and save the transcript."
    )

    parser.add_argument(
        "--force-retranscribe",
        action="store_true",
        help="Ignore the saved transcript and transcribe again."
    )

    return parser.parse_args()


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main() -> int:

    args = parse_args()

    chunks: list[str] = []

    try:

        from video_learning.transcriber import (
            extract_video_id,
            try_youtube_captions,
            transcribe_all,
        )

        from video_learning.audio_processor import (
            cleanup_audio,
            process_input,
        )

        # ---------------------------------------------
        # VIDEO VALIDATION
        # ---------------------------------------------

        video_id = extract_video_id(
            args.url
        )

        print("\n" + "=" * 72)

        print(
            "PADHO WITH PRATYUSH - VIDEO LEARNING TEST"
        )

        print(
            "Video ID:",
            video_id
        )

        print(
            "Spoken language:",
            args.language
        )

        print(
            "Summary language: English"
        )

        print(
            "Playlist Qdrant index: NOT USED"
        )

        print("=" * 72)

        # ---------------------------------------------
        # OUTPUT FOLDER
        # ---------------------------------------------

        output_dir = Path(
            "video_learning_test_output"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # ---------------------------------------------
        # TRANSCRIPT CACHE
        # ---------------------------------------------

        transcript_path = output_dir / (
            f"{video_id}_{args.language}_transcript.txt"
        )

        transcript = None

        method = None

        # Reuse a previous transcript if it exists.
        if (
            transcript_path.is_file()
            and not args.force_retranscribe
        ):

            saved = transcript_path.read_text(
                encoding="utf-8"
            ).strip()

            if len(saved) >= 30:

                transcript = saved

                method = "Saved transcript cache"

                print(
                    "\n[CACHE HIT] Reusing saved transcript."
                )

        # ---------------------------------------------
        # TRANSCRIPTION
        # ---------------------------------------------

        if not transcript:

            print(
                "\n[1/4] Starting transcription..."
            )

            # First try existing captions unless forced to audio.
            if not args.force_audio:

                print(
                    "Checking matching YouTube captions..."
                )

                transcript = try_youtube_captions(
                    args.url,
                    language=args.language
                )

                if transcript:

                    method = "YouTube captions"

                    print(
                        "[OK] Captions retrieved."
                    )

            # Fallback to Whisper.
            if not transcript:

                print(
                    "Downloading audio and starting Groq Whisper..."
                )

                chunks = process_input(
                    args.url
                )

                transcript = transcribe_all(
                    chunks,
                    language=args.language
                )

                method = "Groq Whisper"

                print(
                    "[OK] Whisper transcription completed."
                )

            transcript = (
                transcript or ""
            ).strip()

            if len(transcript) < 30:

                raise RuntimeError(
                    "Transcript is empty or unexpectedly short."
                )

            transcript_path.write_text(
                transcript,
                encoding="utf-8"
            )

            print(
                "Transcript saved:",
                transcript_path.resolve()
            )

        # ---------------------------------------------
        # TRANSCRIPT REPORT
        # ---------------------------------------------

        print(
            "\nTranscription method:",
            method
        )

        print(
            "Transcript length:",
            f"{len(transcript):,} characters"
        )

        print(
            "\nTranscript preview:\n"
        )

        print(
            transcript[:2000]
        )

        # ---------------------------------------------
        # TRANSCRIPTION-ONLY MODE
        # ---------------------------------------------

        if args.transcription_only:

            print(
                "\n[PASS] Transcription completed."
            )

            print(
                "Summary generation was skipped."
            )

            return 0

        # ---------------------------------------------
        # TITLE GENERATION
        # ---------------------------------------------

        from video_learning.summarizer import (
            generate_title,
            summarize,
        )

        print(
            "\n[2/4] Generating English video title..."
        )

        title = generate_title(
            transcript,
            output_language="en"
        )

        print(
            "English title:",
            title
        )

        # ---------------------------------------------
        # ENGLISH SUMMARY
        # ---------------------------------------------

        print(
            "\n[3/4] Generating English study summary..."
        )

        summary = summarize(
            transcript,
            output_language="en"
        )

        summary_path = output_dir / (
            f"{video_id}_{args.language}_english_summary.md"
        )

        summary_path.write_text(
            f"# {title}\n\n{summary}\n",
            encoding="utf-8"
        )

        print(
            "\nEnglish summary saved:",
            summary_path.resolve()
        )

        print(
            "\nSummary preview:\n"
        )

        print(
            summary[:3000]
        )

        # ---------------------------------------------
        # VIDEO Q&A
        # ---------------------------------------------

        if args.question:

            print(
                "\n[4/4] Testing transcript-grounded Q&A..."
            )

            from video_learning.rag_engine import (
                build_rag_chain,
                ask_question,
            )

            video_rag = build_rag_chain(
                transcript
            )

            answer = ask_question(
                video_rag,
                args.question
            )

            print(
                "\nQuestion:",
                args.question
            )

            print(
                "\nAnswer:\n",
                answer
            )

        else:

            print(
                "\n[4/4] Q&A skipped."
            )

        print("\n" + "=" * 72)

        print(
            "[PASS] VIDEO ANALYSIS COMPLETED."
        )

        print(
            "Transcript language:",
            args.language
        )

        print(
            "Summary language: English"
        )

        print("=" * 72)

        return 0

    except KeyboardInterrupt:

        print(
            "\nTest cancelled."
        )

        return 130

    except Exception as exc:

        print(
            "\n[FAIL]",
            type(exc).__name__,
            str(exc)
        )

        return 1

    finally:

        if chunks:

            cleanup_audio(
                chunks
            )


# ---------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":

    sys.exit(
        main()
    )
