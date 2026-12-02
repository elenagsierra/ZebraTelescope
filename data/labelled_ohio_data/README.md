# Label Ohio zebra videos

Open [Ohio Label Studio](https://l9tgb0bk-18081.use.devtunnels.ms/) and sign in with the GitHub account used for the VS Code tunnel, then your lab Label Studio account. Choose **Ohio Zebras WIDE** (6 clips) or **Ohio Zebras LONG** (17 clips). Both projects already contain their videos and labeling interface.

## Draw and export boxes

1. Pause the video, select **Zebra**, and draw one tight rectangle per visible zebra. Each rectangle creates a track for that animal.
2. Step forward one frame at a time using the player's frame controls. Select each existing track and adjust its box for that frame. Add a keyframe if you want to record an unchanged box explicitly. End or disable a track when its zebra is no longer visible.
3. Review the timeline before submitting. Label Studio can interpolate between manual keyframes, so review any intervening frames where the zebra moves or becomes hidden.
4. Export **JSON** from each project. Submit a task only after reviewing the entire clip, including frames with no zebras. An empty submitted annotation means the entire clip has no zebras.

## Export COCO for evaluation

The completed WIDE labels are in [Label Studio JSON](annotations/WIDE/label-studio.json) and [COCO JSON](annotations/WIDE/coco.json). The COCO image paths refer to frames extracted from the original Ohio clips. With the source videos available through Git LFS and FFmpeg on your PATH, run this from `data/labelled_ohio_data` to generate `coco.json` and the JPEGs for the evaluator.

```bash
python export_coco.py annotations/WIDE/label-studio.json --output exports/telescope-wide
```

Add `--annotations-only` to generate just the COCO JSON. The repository stores the annotations and source videos to avoid duplicating the footage as JPEGs.

Save the full Label Studio JSON downloads as `exports/WIDE.json` and `exports/LONG.json` on the machine that has the source videos. From this directory, run:

```bash
python export_coco.py exports/WIDE.json exports/LONG.json --output exports/telescope
```

Send Aaron the whole `exports/telescope/` directory. It contains `coco.json` and the corresponding JPEGs under `images/`. The exporter expands video keyframes into per-frame pixel boxes and retains reviewed frames with zero boxes. Skipped and unsubmitted clips are excluded. The export preserves the lens, distance ranges, source path and zero-based source frame index on each image.

The evaluation category is `animal` (ID 1), matching the MegaDetector pruning and quantization evaluator. Each exported box also has `species: "zebra"`. When running that evaluator's dataset tooling, place the directory under its data root as `telescope/`, which the split generator treats as test-only. Use a new output directory when re-exporting.
