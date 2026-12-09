from pathlib import Path
import shutil
from remotezip import RemoteZip

URL = (
    "https://zenodo.org/records/24528900/"
    "files/sample_videos.zip"
)

PROJECT_ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "songdo_traffic"
    / "videos"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_VIDEOS = [
    "sample_videos/S_D10_2022-10-07_PM5_60s.mp4",
    "sample_videos/T_D10_2022-10-07_PM5_60s.mp4",
    "sample_videos/U_D10_2022-10-07_PM5_60s.mp4",
]

print("Connecting to Songdo dataset...")

with RemoteZip(URL) as archive:
    for video in SELECTED_VIDEOS:
        info = archive.getinfo(video)
        filename = Path(video).name
        output_path = OUTPUT_DIR / filename
        size_mb = info.file_size / (1024 * 1024)

        if output_path.exists() and output_path.stat().st_size == info.file_size:
            print(f"[SKIPPED] {filename} already exists ({size_mb:.2f} MB)")
            continue

        print(f"[DOWNLOADING] {filename} ({size_mb:.2f} MB)...")
        with archive.open(video) as src, open(output_path, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)

        print(f"[SAVED] {output_path}")

print("\nDownload completed.")
