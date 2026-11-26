
from video_processor import transcribe_video

video_path = input("Enter video file path: ").strip().strip('"')

try:
    result = transcribe_video(video_path)

    print("\nLanguage:", result["language"])
    print("Word count:", result["word_count"])
    print("\nTRANSCRIPT:")
    print(result["transcript"])

except Exception as e:
    print("Error:", e)
