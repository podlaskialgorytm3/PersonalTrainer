"""
How far is each model from ViTPose, a large and slow model used here as an approximate reference.

ViTPose is NOT ground truth - it can be wrong too, and it places joints following the COCO convention
(the same as YOLO and RTMPose, slightly different from MediaPipe, mostly at the hips).

Usage (after compare_my_recordings.py, which creates the keypoints of the other models):
    python vitpose_reference.py
Needs: pip install transformers. The first run downloads the model. Results: my_results/vitpose_comparison.csv
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import pandas as pd
import torch

import compare_my_recordings as c
import pose_compare as pc


MODEL_NAME = "usyd-community/vitpose-plus-large"
KEY = "vitpose_large"
JOINTS = ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]
MIN_REFERENCE_CONF = 0.5   # frames where ViTPose itself is unsure are skipped


class VitPoseRunner:
    """Person detector (YOLOX from rtmlib) + ViTPose on the largest person."""

    def __init__(self):
        from rtmlib import Body
        from transformers import AutoProcessor, VitPoseForPoseEstimation

        self._detect = Body(mode="balanced", backend="onnxruntime", device="cpu").det_model
        self._processor = AutoProcessor.from_pretrained(MODEL_NAME)
        self._model = VitPoseForPoseEstimation.from_pretrained(MODEL_NAME).to("mps").eval()

    def infer(self, frame_bgr: np.ndarray, timestamp_ms: int):
        t0 = time.perf_counter()
        boxes = np.asarray(self._detect(frame_bgr))
        if len(boxes) == 0:
            return None, (time.perf_counter() - t0) * 1000.0
        x0, y0, x1, y1 = boxes[pc._largest_person(boxes)][:4]
        box = [[float(x0), float(y0), float(x1 - x0), float(y1 - y0)]]
        image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self._processor(image, boxes=[box], return_tensors="pt").to("mps")
        with torch.no_grad():
            # dataset_index 0 = the COCO head of the ViTPose+ model
            outputs = self._model(**inputs, dataset_index=torch.tensor([0], device="mps"))
        person = self._processor.post_process_pose_estimation(outputs, boxes=[box])[0][0]
        xy = person["keypoints"].cpu().numpy().astype(np.float32)
        conf = person["scores"].cpu().numpy().astype(np.float32)
        return pc.PoseResult(xy, conf), (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        pass


pc.MODELS_BY_KEY[KEY] = pc.ModelSpec(KEY, "ViTPose+ Large", "ViTPose")
_create_other_runner = pc.create_runner
pc.create_runner = lambda key: VitPoseRunner() if key == KEY else _create_other_runner(key)


def _points(df: pd.DataFrame, name: str) -> np.ndarray:
    return df[[f"{name}_x", f"{name}_y"]].to_numpy(float)


def main() -> None:
    rows = []
    for video in c.VIDEOS:
        print(f"[RUN] {video.key} ...", flush=True)
        reference = pc.extract(video, KEY)
        others = {k: pd.read_csv(pc.result_path(video.key, k)) for k in c.MODEL_KEYS}
        side = pc.pick_side([reference, *others.values()]) if video.side == "auto" else "both"
        sides = ["left", "right"] if side == "both" else [side]
        torso = np.nanmedian(np.linalg.norm(
            (_points(reference, "left_shoulder") + _points(reference, "right_shoulder")) / 2
            - (_points(reference, "left_hip") + _points(reference, "right_hip")) / 2, axis=1))

        reference_angle = pc.exercise_angle(reference, video, side)
        reference_reps = pc.count_reps_for(reference, video, reference_angle, extension_offset=c.RELAX)[0]

        for key, df in others.items():
            assert (df["frame"].to_numpy() == reference["frame"].to_numpy()).all(), "different frames"
            angle = pc.exercise_angle(df, video, side)
            row = {"nagranie": video.key, "model": pc.MODELS_BY_KEY[key].label}
            for joint in JOINTS:
                errors = []
                for s in sides:
                    name = f"{s}_{joint}"
                    distance = np.linalg.norm(_points(df, name) - _points(reference, name), axis=1)
                    errors.append(distance[reference[f"{name}_c"].to_numpy() >= MIN_REFERENCE_CONF])
                errors = np.concatenate(errors)
                errors = errors[~np.isnan(errors)]
                row[f"{joint}_%"] = round(100 * float(np.median(errors)) / torso, 1) if len(errors) else np.nan
                if joint == "elbow":
                    row["elbow_p95_%"] = round(100 * float(np.quantile(errors, 0.95)) / torso, 1)
            row["kat_lokcia_roznica_st"] = round(float((angle - reference_angle).abs().median()), 1)
            row["powt_recznie"] = video.true_reps
            row["powt_vitpose"] = reference_reps
            rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(c.OUTPUT_DIR / "vitpose_comparison.csv", index=False)
    print(table.to_string(index=False))
    print("\n=== srednia z 5 nagran (mniej = blizej ViTPose) ===")
    print(table.groupby("model", sort=False).mean(numeric_only=True).drop(columns=["powt_recznie", "powt_vitpose"]).round(1).to_string())


if __name__ == "__main__":
    main()
