#!/usr/bin/env python3
"""Prepare Ohio zebra video tasks and launch a local Label Studio instance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import quote


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "unlabelled_Ohio_videos"
MEDIA = HERE / "media"
TASKS = HERE / "tasks"
LENSES = {"WIDE": "WIDE", "TELE": "LONG"}
FPS = 30
GPU_INPUT = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
GPU_ENCODER = [
    "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "18",
    "-b:v", "0", "-maxrate", "80M", "-bufsize", "160M",
]
CPU_ENCODER = ["-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p"]


def describe(relative_path):
    lens_match = re.match(r"DWARF3_(WIDE|TELE)_", relative_path.name)
    sighting = relative_path.parent.name
    distances = re.findall(r"(\d+)(?:-(\d+))?m\b", sighting)
    if not lens_match or not distances:
        raise ValueError(f"Missing lens or distance in {relative_path}")

    lens = LENSES[lens_match[1]]
    ranges = [
        {"min_m": int(low), "max_m": int(high or low)}
        for low, high in distances
    ]
    distance = " / ".join(
        f"{low}–{high} m" if high else f"{low} m" for low, high in distances
    )
    return {
        "lens": lens,
        "distance": distance,
        "distance_ranges_m": ranges,
        "sighting": sighting,
        "source_video": relative_path.as_posix(),
        "clip_details": f"{lens} · ~{distance} · {relative_path.name}",
    }


def video_stream(path):
    output = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,nb_frames,r_frame_rate,avg_frame_rate,width,height",
            "-of", "json", str(path),
        ],
        text=True,
    )
    return json.loads(output)["streams"][0]


def prepare_video(source, target, use_gpu=False):
    original = video_stream(source)
    if original["r_frame_rate"] != f"{FPS}/1":
        raise ValueError(f"Expected nominal {FPS} fps in {source}")
    frame_count = int(original["nb_frames"])

    def matches(stream):
        return (
            stream.get("codec_name") == "h264"
            and stream.get("r_frame_rate") == f"{FPS}/1"
            and stream.get("avg_frame_rate") == f"{FPS}/1"
            and stream.get("nb_frames") == str(frame_count)
            and (stream.get("width"), stream.get("height")) == (original["width"], original["height"])
        )

    if target.exists() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        if matches(video_stream(target)):
            return frame_count

    print(f"Preparing {source.name}", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary_dir:
        temporary = Path(temporary_dir) / target.name
        # Retimestamp by decoded frame index so no frames are dropped or duplicated.
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
                *(GPU_INPUT if use_gpu else ["-threads", "4"]),
                "-i", str(source), "-map", "0:v:0", "-an",
                "-vf", f"settb=1/{FPS},setpts=N", "-r", str(FPS),
                "-fps_mode", "cfr", *(GPU_ENCODER if use_gpu else CPU_ENCODER),
                "-movflags", "+faststart", str(temporary),
            ],
            check=True,
        )
        if not matches(video_stream(temporary)):
            raise ValueError(f"Converted frame count or frame rate differs for {source}")
        temporary.replace(target)
    return frame_count


def select_gpu(source, encoder):
    if encoder == "cpu":
        return False
    probe = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", *GPU_INPUT, "-i", str(source),
         "-map", "0:v:0", "-an", "-frames:v", "1", *GPU_ENCODER, "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        return True
    if encoder == "gpu":
        raise ValueError(f"NVIDIA video acceleration failed:\n{probe.stderr.strip()}")
    print("NVIDIA video acceleration unavailable. Using CPU encoding.", flush=True)
    return False


def prepare(encoder="auto"):
    for program in ("ffmpeg", "ffprobe"):
        if not shutil.which(program):
            raise ValueError(f"Install {program} and make it available on PATH.")

    sources = sorted(path for path in SOURCE.rglob("*") if path.suffix.lower() == ".mp4")
    if not sources:
        raise ValueError(f"No MP4 videos found under {SOURCE}")

    use_gpu = select_gpu(sources[0], encoder)
    print(f"Video encoding: {'NVIDIA NVENC' if use_gpu else 'CPU (libx264)'}", flush=True)
    grouped = {lens: [] for lens in LENSES.values()}
    def make_task(source):
        relative = source.relative_to(SOURCE)
        data = describe(relative)
        media_path = Path(data["lens"]) / relative
        data["frame_count"] = prepare_video(source, MEDIA / media_path, use_gpu)
        data["video"] = "/data/local-files/?d=" + quote(media_path.as_posix())
        return data

    # The lab GPU has three hardware encoders. Keep CPU preparation sequential.
    with ThreadPoolExecutor(max_workers=3 if use_gpu else 1) as pool:
        for data in pool.map(make_task, sources):
            grouped[data["lens"]].append({"data": data})

    TASKS.mkdir(exist_ok=True)
    for lens, tasks in grouped.items():
        manifest = TASKS / f"{lens}.json"
        manifest.write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n")
        print(f"{lens} — {len(tasks)} videos in {manifest}")


def start(port):
    executable = shutil.which("label-studio")
    if not executable:
        raise ValueError("Install Label Studio in the active environment first.")
    MEDIA.mkdir(exist_ok=True)
    os.environ.setdefault("LABEL_STUDIO_DEBUG", "false")
    os.environ.setdefault("LABEL_STUDIO_SENTRY_DSN", "")
    os.environ["LABEL_STUDIO_BASE_DATA_DIR"] = str(HERE / ".label-studio")
    os.environ["LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED"] = "true"
    os.environ["LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT"] = str(MEDIA)
    os.execv(
        executable,
        [
            executable, "start", "--internal-host", "127.0.0.1", "--port", str(port),
            "--no-browser",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare", help="Convert Ohio clips and build import manifests")
    preparation.add_argument("--encoder", choices=("auto", "gpu", "cpu"), default="auto",
                             help="Use NVIDIA GPU when available (default: auto)")
    server = commands.add_parser("start", help="Start the local Label Studio server")
    server.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.encoder)
        else:
            start(args.port)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
