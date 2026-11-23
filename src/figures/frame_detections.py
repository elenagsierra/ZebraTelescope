"""
Draw a .tflite's detections (confidence >= 0.3, the evaluation's precision and recall threshold) on one video frame, run
as in device_benchmark/eval_tflite.py (LiteRT, MegaDetector's preprocessing at the file's fixed input shape).

From src/figures, where the clip is readable (it's in Git LFS):
    python frame_detections.py <clip.mp4> --arch redwood_960_p40 --precision int8 --time 20
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "device_benchmark"), str(HERE.parent / "pruning_quantization")]
import checkpoints
import eval_tflite
import evaluate
import export

BOX_COLOR = "#22C55E"  # Label Studio's Zebra label green (data/labelled_ohio_data/label_config.xml)


def frame_at(video, seconds):
    """The frame at `seconds`, decoded in order and unrotated, as dataset.build_telescope reads the clips."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"can't open {video} (still a Git LFS pointer?)")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    index = round(seconds * cap.get(cv2.CAP_PROP_FPS))
    for _ in range(index + 1):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"{video} has no frame {index}")
    cap.release()
    return Image.fromarray(frame[..., ::-1]), index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--arch", default="redwood_960_p40", help="an architecture from export.py --list")
    p.add_argument("--precision", default="int8", choices=["fp32", "int8"])
    p.add_argument("--time", type=float, default=20, help="seconds into the clip")
    p.add_argument("--out", type=Path, help="output image (default: poster/<arch>_<precision>_<clip>_<time>s.png)")
    a = p.parse_args()

    image, index = frame_at(a.video, a.time)
    arch = {x.name: x for x in export.architectures()}[a.arch]
    path = eval_tflite.HERE / "models" / f"{arch.name}_{a.precision}.tflite"
    info = json.loads(path.with_suffix(".json").read_text())
    _, detector = export.load_float(arch, checkpoints.MODELS_DIR, "cpu")
    model = eval_tflite.with_model(detector, eval_tflite.TFLiteModel(path, info))
    model.device = "cpu"
    with tempfile.TemporaryDirectory() as tmp:
        frame = Path(tmp) / "frame.png"
        image.save(frame)
        images = eval_tflite.Preprocessed(detector, [str(frame)], arch.img, info["input_shape"][2:])
        (result,) = evaluate.predict(model, images, arch.img, conf=evaluate.PR_CONF)

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=round(image.height / 10))  # 216 px on a 2160 px frame
    w, h = image.size
    for d in result["detections"]:
        x, y, bw, bh = d["bbox"]
        box = [x * w, y * h, (x + bw) * w, (y + bh) * h]
        draw.rectangle(box, outline=BOX_COLOR, width=max(8, round(h / 90)))  # 24 px on a 2160 px frame
        draw.text((box[0], box[1] - 2), f"{d['conf']:.2f}", fill=BOX_COLOR, font=font, anchor="lb")
    out = a.out or HERE / "poster" / f"{arch.name}_{a.precision}_{a.video.stem}_{a.time:g}s.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print(f"{path.name} on {a.video.name} frame {index} ({a.time:g} s): {len(result['detections'])} detections -> {out}")


if __name__ == "__main__":
    main()
