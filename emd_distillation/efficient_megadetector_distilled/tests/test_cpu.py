"""CPU tests for the parts that do not need torch (run: python -m pytest tests -q, or python tests/test_cpu.py)."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mdkd.common import hash_split, letterbox, split_groups, stable_hash, subset_md, write_md_json  # noqa: E402
from mdkd.evaluate import evaluate, roc_auc  # noqa: E402
from mdkd.gzcd import gt_to_md, parse_metadata  # noqa: E402
from mdkd.labels import build_dataset  # noqa: E402
from mdkd.serengeti import _Smallest, cct_to_md, site_of  # noqa: E402


def det(b, conf=0.9, cat="1"):
    return {"category": cat, "conf": conf, "bbox": b}


REF = {"images": [
    {"file": "a.jpg", "detections": [det([0.1, 0.1, 0.2, 0.2]), det([0.5, 0.5, 0.3, 0.3])]},
    {"file": "b.jpg", "detections": [det([0.2, 0.2, 0.1, 0.1])]},
    {"file": "c.jpg", "detections": []},
]}


def test_perfect():
    r = evaluate(REF, REF, ref_conf=0.3)["animal"]
    assert r["AP50"] == 1.0 and r["AP50-95"] == 1.0 and r["F1"] == 1.0 and r["img_AUC"] == 1.0, r


def test_low_conf_fp_does_not_hurt():
    pred = json.loads(json.dumps(REF))
    pred["images"][2]["detections"] = [det([0.4, 0.4, 0.1, 0.1], conf=0.1)]
    r = evaluate(REF, pred)["animal"]
    assert r["AP50"] == 1.0, r


def test_high_conf_fp():
    ref = {"images": [{"file": "a.jpg", "detections": [det([0.1, 0.1, 0.2, 0.2]), det([0.5, 0.5, 0.3, 0.3])]}]}
    pred = {"images": [{"file": "a.jpg", "detections": [
        det([0.8, 0.0, 0.1, 0.1], 0.99), det([0.1, 0.1, 0.2, 0.2], 0.9), det([0.5, 0.5, 0.3, 0.3], 0.8)]}]}
    r = evaluate(ref, pred)["animal"]
    assert abs(r["AP50"] - 2 / 3) < 1e-9, r


def test_half_recall():
    pred = {"images": [{"file": "a.jpg", "detections": [det([0.1, 0.1, 0.2, 0.2])]},
                       {"file": "b.jpg", "detections": []}, {"file": "c.jpg", "detections": []}]}
    ref = {"images": [{"file": "a.jpg", "detections": [det([0.1, 0.1, 0.2, 0.2]), det([0.5, 0.5, 0.3, 0.3])]},
                      {"file": "b.jpg", "detections": []}, {"file": "c.jpg", "detections": []}]}
    r = evaluate(ref, pred)["animal"]
    assert abs(r["AP50"] - 51 / 101) < 1e-9, r
    assert r["R"] == 0.5 and r["P"] == 1.0


def test_iou_thresholds():
    # IoU of the shifted box with the reference = 0.6/(2-0.6) ... use a 0.2x0.2 box shifted by 0.05 -> IoU 0.6
    ref = {"images": [{"file": "a.jpg", "detections": [det([0.1, 0.1, 0.2, 0.2])]}]}
    pred = {"images": [{"file": "a.jpg", "detections": [det([0.15, 0.1, 0.2, 0.2])]}]}
    r = evaluate(ref, pred)["animal"]
    assert r["AP50"] == 1.0 and r["AP75"] == 0.0, r


def test_ref_threshold_and_categories():
    ref = {"images": [{"file": "a.jpg", "detections": [det([0.1, 0.1, 0.2, 0.2], 0.2),
                                                        det([0.5, 0.5, 0.2, 0.2], 0.9, "2")]}]}
    pred = {"images": [{"file": "a.jpg", "detections": [det([0.5, 0.5, 0.2, 0.2], 0.9, "2")]}]}
    r = evaluate(ref, pred, ref_conf=0.3, categories=("1", "2"))
    assert r["animal"]["n_gt"] == 0 and r["person"]["AP50"] == 1.0 and r["agnostic"]["AP50"] == 1.0, r


def test_size_buckets():
    ref = {"images": [{"file": "a.jpg", "detections": [det([0.0, 0.0, 0.05, 0.05]), det([0.5, 0.5, 0.4, 0.4])]}]}
    pred = {"images": [{"file": "a.jpg", "detections": [det([0.5, 0.5, 0.4, 0.4])]}]}
    r = evaluate(ref, pred)["animal"]
    assert r["AP50_large"] == 1.0 and r["AP50_small"] == 0.0 and r["n_gt_small"] == 1, r


def test_auc():
    lab = np.array([True, True, False, False])
    assert roc_auc(lab, np.array([0.9, 0.8, 0.1, 0.2])) == 1.0
    assert roc_auc(lab, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_letterbox():
    im = np.zeros((1536, 2048, 3), np.uint8)
    out, r, (dw, dh) = letterbox(im, 1280, auto=True, stride=64)
    assert out.shape[1] == 1280 and out.shape[0] % 64 == 0 and abs(r - 0.625) < 1e-9, (out.shape, r)
    out, r, _ = letterbox(im, 640, auto=False)
    assert out.shape[:2] == (640, 640)


def test_labels_dataset():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for src in ["a", "b"]:
            for k in range(3):
                (d / src / "sub").mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 48)).save(d / src / "sub" / f"{k}.jpg")
        md_a = [{"file": "sub/0.jpg", "detections": [det([0.1, 0.2, 0.3, 0.4], 0.9), det([0.1, 0.1, 0.1, 0.1], 0.1)]},
                {"file": "sub/1.jpg", "detections": [det([0.9, 0.9, 0.3, 0.3], 0.5, "2")]},
                {"file": "sub/2.jpg", "detections": []}]
        write_md_json(md_a, d / "a.json")
        write_md_json([{"file": "sub/0.jpg", "detections": []}], d / "b.json")
        y = build_dataset([
            {"name": "a", "images": d / "a", "labels": d / "a.json",
             "splits": {"sub/0.jpg": "train", "sub/1.jpg": "val", "sub/2.jpg": "test"}},
            {"name": "b", "images": d / "b", "labels": d / "b.json",
             "splits": {"sub/0.jpg": "train", "sub/1.jpg": "test"}},  # sub/1 not in b.json -> left out
        ], d / "ds", conf=0.3)
        lab = (d / "ds" / "labels" / "a" / "sub" / "0.txt").read_text().split()
        assert lab[0] == "0" and np.allclose([float(v) for v in lab[1:]], [0.25, 0.4, 0.3, 0.4]), lab
        lab = (d / "ds" / "labels" / "a" / "sub" / "1.txt").read_text().split()  # clipped at the image border
        assert lab[0] == "1" and np.allclose([float(v) for v in lab[1:]], [0.95, 0.95, 0.1, 0.1]), lab
        train = (d / "ds" / "train.txt").read_text().split()
        assert len(train) == 2 and all(Path(p).exists() and "/images/" in p for p in train)
        assert len((d / "ds" / "test_a.txt").read_text().split()) == 1 and not (d / "ds" / "test_b.txt").exists()
        import yaml
        data = yaml.safe_load(y.read_text())
        assert data["train"] == "train.txt" and data["val"] == "val.txt" and data["names"][0] == "animal"
        assert (d / "ds" / "data_test_a.yaml").exists()


def test_gzcd_metadata_layouts():
    flat = {"images": [{"uuid": "u1", "width": 100, "height": 50, "card_id": "A"},
                       {"uuid": "u2", "width": 100, "height": 50, "card_id": "B"}],
            "annotations": [{"image_uuid": "u1", "bbox": [10, 5, 20, 10], "category_id": 0, "annot_uuid": "x"},
                            {"image_uuid": "u1", "bbox": [0, 0, 5, 5], "category_id": 3},
                            {"image_uuid": "u2", "bbox": [0, 0, 50, 25], "category_id": 19}]}
    nested = [{"uuid": "u1", "width": 100, "height": 50, "annotations": [flat["annotations"][0]]},
              {"uuid": "u2", "width": 100, "height": 50, "annotations": [flat["annotations"][2]]}]
    for meta in (flat, nested):
        images, annots, cats = parse_metadata(meta)
        assert set(images) == {"u1", "u2"}, images.keys()
        assert len(annots["u2"]) == 1
    coco = {"categories": [{"id": 1, "species": "grevy's zebra"}, {"id": 20, "species": "car"}],
            "images": [{"id": 7, "file_name": "images/u1.jpg", "width": 100, "height": 50},
                       {"id": 8, "file_name": "images/u2.jpg", "width": 100, "height": 50}],
            "annotations": [{"id": 1, "image_id": 7, "bbox": [10, 5, 20, 10], "category_id": 1},
                            {"id": 2, "image_id": 8, "bbox": [0, 0, 50, 25], "category_id": 20}]}
    images, annots, cats = parse_metadata(coco)
    assert set(images) == {"u1", "u2"} and len(annots["u1"]) == 1 and cats == {1: "grevy's zebra", 20: "car"}
    d1, _ = gt_to_md("u1", images["u1"], annots["u1"], cats, {"upright_size": [100, 50]})
    d2, _ = gt_to_md("u2", images["u2"], annots["u2"], cats, {"upright_size": [100, 50]})
    assert d1[0]["category"] == "1" and np.allclose(d1[0]["bbox"], [0.1, 0.1, 0.2, 0.2]) and d2[0]["category"] == "3"
    images, annots, cats = parse_metadata(flat)
    info = {"upright_size": [100, 50]}
    dets, status = gt_to_md("u1", images["u1"], annots["u1"], cats, info)
    assert status == "ok" and len(dets) == 1 and np.allclose(dets[0]["bbox"], [0.1, 0.1, 0.2, 0.2])  # 'ignore' dropped
    dets, _ = gt_to_md("u2", images["u2"], annots["u2"], cats, info)
    assert dets[0]["category"] == "3"  # car -> vehicle
    dets, status = gt_to_md("u1", images["u1"], annots["u1"], cats, {"upright_size": [50, 100]})
    assert status == "rotated_frame" and dets == []


def test_split_groups():
    group_of = {f"u{i}": f"c{i % 25}" for i in range(500)}
    split = split_groups(group_of, {"test": 0.2, "val": 0.1}, 0)
    by_group = {}
    for u, s in split.items():
        by_group.setdefault(group_of[u], set()).add(s)
    assert all(len(v) == 1 for v in by_group.values())  # a group never spans two splits
    n = {s: sum(v == s for v in split.values()) for s in ("train", "val", "test")}
    assert 60 <= n["test"] <= 200 and 20 <= n["val"] <= 100 and n["train"] > 250, n
    one = split_groups({f"u{i}": "same" for i in range(100)}, {"test": 0.2, "val": 0.1}, 0)  # falls back
    assert set(one.values()) == {"train", "val", "test"}


def test_serengeti_sites():
    assert site_of("S1/B04/B04_R1/S1_B04_R1_PICT0001.JPG") == "B04"
    splits = {hash_split(f"site{i}") for i in range(200)}
    assert splits == {"train", "val", "test"}
    assert hash_split("B04") == hash_split("B04")


def test_subset_md():
    with tempfile.TemporaryDirectory() as d:
        p = subset_md({"images": [{"file": "a"}, {"file": "b"}]}, ["b"], Path(d) / "s.json")
        assert [i["file"] for i in json.loads(p.read_text())["images"]] == ["b"]


def test_report_and_pixel_parsing():
    import pandas as pd

    from mdkd.benchmark import parse_benchmark_log
    from mdkd.report import build, technique_table
    log = "Init: 12000\nInference (avg): 23456.7\nPeak memory footprint (MB): init=10.5 overall=42.25\n"
    r = parse_benchmark_log(log)
    assert abs(r["avg_ms"] - 23.4567) < 1e-6 and r["peak_mem_MB"] == 42.25 and r["init_ms"] == 12.0, r
    rows = []
    for st in ["yolo11s", "yolo26n"]:
        for i, t in enumerate(["sup", "fi", "ld", "fi_ld"]):
            for es in ["gzcd_test_teacher", "gzcd_test_human"]:
                rows.append({"model": f"{st}__{t}", "student": st, "technique": t, "precision": "fp32", "eval_set": es,
                             "AP50-95": 0.5 + 0.01 * i, "AP50": 0.8, "F1": 0.7})
    for es in ["gzcd_test_teacher", "gzcd_test_human"]:
        rows.append({"model": "redwood", "student": None, "technique": None, "precision": "fp32", "eval_set": es,
                     "AP50-95": 0.6, "AP50": 0.9, "F1": 0.8})
    for prec, v in [("pt_subset", 0.55), ("litert_int8", 0.52)]:
        rows.append({"model": "yolo11s__fi_ld", "student": "yolo11s", "technique": "fi_ld", "precision": prec,
                     "eval_set": "gzcd_test_teacher", "AP50-95": v})
    acc = pd.DataFrame(rows)
    t = technique_table(acc, "gzcd_test_teacher")
    assert abs(float(t.loc[t.student == "yolo11s", "Δfi_ld"].iloc[0]) - 0.03) < 1e-9
    eff = pd.DataFrame([{"model": "redwood", "params_M": 140.0, "GFLOPs": 209.8, "torch_cpu_ms": 2000.0},
                        *[{"model": f"{st}__{t}", "params_M": 9.4, "GFLOPs": 21.5, "torch_cpu_ms": 100.0}
                          for st in ["yolo11s", "yolo26n"] for t in ["sup", "fi", "ld", "fi_ld"]]])
    nan_rows = acc[acc.eval_set == "gzcd_test_human"].assign(eval_set="serengeti_test_teacher", **{"AP50-95": float("nan")})
    acc = pd.concat([acc, nan_rows], ignore_index=True)  # an eval set with no reference boxes (AP = NaN)
    with tempfile.TemporaryDirectory() as d:
        text = build(d, acc, eff, None).read_text()
        assert "No plot for serengeti_test_teacher" in text
        assert "AP retained vs teacher" in text and "Δlitert_int8" in text and "CPU ×faster" in text
        assert (Path(d) / "pareto_gzcd_test_teacher.png").exists()


def test_sampler_is_order_independent():
    items = [{"file": f"f{i}.jpg"} for i in range(1000)]
    a, b = _Smallest(10), _Smallest(10)
    for it in items:
        a.push(stable_hash(0, it["file"]), it)
    for it in reversed(items):
        b.push(stable_hash(0, it["file"]), it)
    assert [x["file"] for x in a.items()] == [x["file"] for x in b.items()]


def test_cct():
    cct = {"images": [{"id": 1, "file_name": "S1/x.JPG", "width": 200, "height": 100}],
           "annotations": [{"image_id": 1, "category_id": 5, "bbox": [20, 10, 40, 20]},
                           {"image_id": 1, "category_id": 0}],
           "categories": [{"id": 5, "name": "zebra"}, {"id": 0, "name": "empty"}]}
    md = cct_to_md(cct)
    assert md == [{"file": "S1/x.JPG", "detections": [{"category": "1", "conf": 1.0, "bbox": [0.1, 0.1, 0.2, 0.2]}]}]


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
