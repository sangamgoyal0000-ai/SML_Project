
from pathlib import Path

from models import TruthLensModels
from video_processor import transcribe_video

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH = PROJECT_ROOT / "data" / "sample.mp4"


def main():
    print("Starting TruthLens Video Analysis...")

    # Step 1: Transcribe video
    video_result = transcribe_video(VIDEO_PATH)
    transcript = video_result["transcript"]

    if not transcript.strip():
        print("No speech detected in video.")
        return

    print("\nTranscription successful!")
    print("Words:", len(transcript.split()))

    # Step 2: Load trained model
    models = TruthLensModels()

    # Step 3: Classify transcript
    # This is an initial smoke test. DistilBERT uses
    # only the first 256 tokens of long transcripts.
    result = models.distilbert.predict(transcript)

    print("\n========== TRUTHLENS RESULT ==========")
    print("Prediction:", result["prediction"])
    print("Scores:", result["scores"])
    print("======================================")

    # Step 4: Save result
    output_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "video_transcript.txt"
    output_file.write_text(transcript, encoding="utf-8")

    print("\nTranscript saved to:", output_file)


if __name__ == "__main__":
    main()
