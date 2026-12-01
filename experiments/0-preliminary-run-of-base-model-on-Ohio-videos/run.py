"""Export an annotated MegaDetector video at the input frame rate."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

output_dir = Path(__file__).resolve().parent
root = output_dir.parents[1]
library = root / "MegaDetector" / "MD_original_library"
sys.path.insert(0, str(library))

from megadetector.detection import run_detector_batch
from megadetector.detection.process_video import ProcessVideoOptions, process_video

run_batch = run_detector_batch.load_and_run_detector_batch


def timed_batch(*args, **kwargs):
    start = perf_counter()
    results = run_batch(*args, **kwargs)
    inference.append(perf_counter() - start)
    return results


run_detector_batch.load_and_run_detector_batch = timed_batch

videos = root / "data" / "unlabelled_Ohio_videos"
inputs = sorted(videos.rglob("*.mp4")) if len(sys.argv) == 1 else map(Path, sys.argv[1:])
failed = []
measurements = []
metrics_path = output_dir / "throughput.json"
for video in inputs:
    relative = video.resolve().relative_to(videos)
    output = output_dir / relative.parent / f"{video.stem}.detections.mp4"
    options = ProcessVideoOptions()
    options.model_file = str(library.parent / "md_v1000.0.0-redwood.pt")
    options.input_video_file = str(video)
    options.render_output_video = True
    options.rendering_confidence_threshold = 0.3
    options.fourcc = "mp4v"

    print(f"Processing {video.name}", flush=True)
    start = perf_counter()
    inference = []
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temp_dir:
            raw = Path(temp_dir) / "megadetector.mp4"
            encoded = Path(temp_dir) / "preview.mp4"
            detections = Path(temp_dir) / "detections.json"
            options.output_json_file = str(detections)
            options.output_video_file = str(raw)
            process_video(options)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(raw), "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded)],
                check=True,
            )
            frames = json.loads(detections.read_text())["images"]
            if any(frame.get("failure") for frame in frames):
                raise RuntimeError("Detector reported failed frames")
            detections.replace(output.with_suffix(".json"))
            encoded.replace(output)
        measurement = {
            "video": relative.as_posix(),
            "frames": len(frames),
            "detector_seconds": sum(inference),
            "end_to_end_seconds": perf_counter() - start,
        }
        measurements.append(measurement)
        metrics_path.write_text(json.dumps(measurements, indent=2) + "\n")
        print(json.dumps(measurement), flush=True)
    except Exception as error:
        print(f"{video.name}: {error}", file=sys.stderr)
        failed.append(video.name)

if failed:
    sys.exit("Failed to export " + ", ".join(failed))
