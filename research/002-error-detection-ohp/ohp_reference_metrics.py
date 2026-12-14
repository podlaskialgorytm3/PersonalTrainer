"""
Values of the OHP technique-error metrics (Issue #10:
"Research & mathematical formulation of technique errors for Overhead Press (OHP)").

Reads cached keypoints and prints, for every repetition, the metrics and the verdict defined in
docs/adr/004-error-detection-over-head-press/over_head_press_errors.md. Two sources:

- the three OHP reference recordings (correct technique) cached by pose_compare.py:
  the "normal" range each error threshold has to stay clear of,
- the team's own OHP recording cached by compare_my_recordings.py, which contains leg drive and
  uneven pressing: a first check that the thresholds catch real errors.

A recording is skipped when it has no cached keypoints for the chosen model
(mediapipe_lite exists only for the reference recordings, mediapipe_heavy only for the own one).

Standard library only (no numpy/pandas), so it runs without the research virtualenv.

Usage:
    python research/002-error-detection-ohp/ohp_reference_metrics.py
    python research/002-error-detection-ohp/ohp_reference_metrics.py --model mediapipe_heavy
    python research/002-error-detection-ohp/ohp_reference_metrics.py --model mediapipe_lite
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import statistics
from pathlib import Path

CACHE_ROOT = Path(__file__).resolve().parent.parent / "001-python-cv-libraries-analysis"

# recording key, folder with its cached keypoints, camera view
RECORDINGS = [
    ("ohp_nasm", "results/exercise_benchmark", "ukos 45°"),
    ("ohp_thrall", "results/exercise_benchmark", "ukos ~30°"),
    ("ohp_scott_herman", "results/exercise_benchmark", "przód, bez nóg"),
    ("ohp", "my_results/keypoints", "przód, własne nagranie"),
]

MIN_KP_CONF = 0.3      # same keypoint-confidence threshold as pose_compare.py
H_RACK = 0.25          # bar height (in torso lengths above the shoulders) below which the bar is in the rack
H_TOP = 0.75           # bar height above which the bar is overhead
ELBOW_LOCKOUT = 150.0  # 2D elbow extension threshold (exercise_comparison.ipynb: 165° is too strict for 2D)
PRE_PRESS_S = 0.5      # leg drive is searched from this long before the bar leaves the rack
SMOOTH_FRAMES = 5      # rolling-median window applied to the knee angle and hip height

# Lower bounds of category C ("partly wrong") from the document; a repetition is reported from C upwards.
ELBOW_TOP_MIN = 150.0  # theta_top
H_BOTTOM_MAX = 0.20    # delta h_bottom
KNEE_DROP_MAX = 12.0   # D_knee
HIP_DIP_MAX = 0.08     # D_hip
TILT_MAX = 6.0         # E_tilt
ELBOW_ASYM_MAX = 10.0  # E_asym
FOREARM_MAX = 25.0     # E_forearm


def point(row: dict, name: str) -> tuple[float, float] | None:
    try:
        if float(row[f"{name}_c"]) < MIN_KP_CONF:
            return None
        return float(row[f"{name}_x"]), float(row[f"{name}_y"])
    except (KeyError, ValueError):
        return None


def mid(a, b):
    return None if a is None or b is None else ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def dist(a, b):
    return None if a is None or b is None else math.hypot(a[0] - b[0], a[1] - b[1])


def angle(a, b, c) -> float | None:
    """Angle (0-180°) at vertex B for the triple A-B-C."""
    if a is None or b is None or c is None:
        return None
    ba, bc = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    norm = math.hypot(*ba) * math.hypot(*bc)
    if norm < 1e-9:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, (ba[0] * bc[0] + ba[1] * bc[1]) / norm))))


def med(values) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def smooth(values: list[float], window: int = SMOOTH_FRAMES) -> list[float]:
    """Rolling median: removes single-frame keypoint jumps before a min/max is taken."""
    half = window // 2
    return [statistics.median(values[max(0, i - half):i + half + 1]) for i in range(len(values))]


def frame_metrics(row: dict) -> dict:
    """Raw per-frame quantities in pixels / degrees (image y axis points down)."""
    p = {n: point(row, n) for n in (
        "nose", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    )}
    s, h, w = mid(p["left_shoulder"], p["right_shoulder"]), mid(p["left_hip"], p["right_hip"]), mid(p["left_wrist"], p["right_wrist"])
    head_ys = [p[n][1] for n in ("nose", "left_ear", "right_ear") if p[n] is not None]

    def forearm(side: str) -> float | None:
        e, wr = p[f"{side}_elbow"], p[f"{side}_wrist"]
        if e is None or wr is None:
            return None
        return math.degrees(math.atan2(abs(wr[0] - e[0]), e[1] - wr[1]))

    tilt = None
    if p["left_wrist"] and p["right_wrist"] and abs(p["right_wrist"][0] - p["left_wrist"][0]) > 1e-6:
        tilt = math.degrees(math.atan((p["right_wrist"][1] - p["left_wrist"][1]) / (p["right_wrist"][0] - p["left_wrist"][0])))

    return {
        "t": float(row["t"]),
        "segment": row["segment"],
        "torso_len": dist(s, h),
        "bar_px": None if s is None or w is None else s[1] - w[1],          # bar (wrist midpoint) above the shoulders
        "head_px": None if not head_ys or w is None else min(head_ys) - w[1],  # bar above the top head keypoint
        "elbow_l": angle(p["left_shoulder"], p["left_elbow"], p["left_wrist"]),
        "elbow_r": angle(p["right_shoulder"], p["right_elbow"], p["right_wrist"]),
        "knee_l": angle(p["left_hip"], p["left_knee"], p["left_ankle"]),
        "knee_r": angle(p["right_hip"], p["right_knee"], p["right_ankle"]),
        "hip_y": None if h is None else h[1],
        "lean": None if s is None or h is None else math.degrees(math.atan2(s[0] - h[0], h[1] - s[1])),
        "tilt": tilt,
        "forearm_l": forearm("left"),
        "forearm_r": forearm("right"),
    }


def find_reps(frames: list[dict]) -> list[tuple[int, int, int]]:
    """State machine on bar height: rack -> overhead -> rack. Returns (start, top, end) frame indices."""
    reps, state, start, top, prev_segment = [], "wait_rack", None, None, None
    for i, f in enumerate(frames):
        if f["segment"] != prev_segment:            # editing cut: reset, as count_reps() in pose_compare.py does
            state, prev_segment = "wait_rack", f["segment"]
        h = f["h"]
        if h is None:
            continue
        if state in ("wait_rack", "rack") and h <= H_RACK:
            state, start = "rack", i               # keeps moving: ends up as the last rack frame before the press
        elif state == "rack" and h >= H_TOP:
            state, top = "up", i
        elif state == "up":
            if h > frames[top]["h"]:
                top = i
            if h <= H_RACK:
                reps.append((start, top, i))
                state, start = "rack", i
    return reps


def verdict(rep: dict) -> str:
    """Errors reported for one repetition, using the thresholds from the document."""
    def over(key: str, limit: float) -> bool:
        return rep[key] is not None and rep[key] > limit

    found = []
    if rep["elbow_top"] is not None and rep["elbow_top"] < ELBOW_TOP_MIN:
        found.append("niepełny wyprost")
    if over("h_bottom", H_BOTTOM_MAX):
        found.append("niepełny powrót")
    if over("knee_drop", KNEE_DROP_MAX) and over("hip_dip", HIP_DIP_MAX):   # both, see section 2.2
        found.append("praca nóg")
    if over("e_tilt", TILT_MAX):
        found.append("przechył sztangi")
    if over("elbow_asym_top", ELBOW_ASYM_MAX):
        found.append("nierówny wyprost")
    if over("forearm_start", FOREARM_MAX):
        found.append("łokcie na starcie")
    # Torso lean is not judged: its direction needs the foot keypoints, which the caches do not contain.
    return ", ".join(found) or "ok"


def analyse(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as fh:
        frames = [frame_metrics(r) for r in csv.DictReader(fh)]

    # Baseline (stands in for the 1-2 s static start required by the recording guide):
    # the frames in the lowest 15% of the bar's travel.
    bars = sorted(f["bar_px"] for f in frames if f["bar_px"] is not None)
    lo, hi = bars[int(0.05 * (len(bars) - 1))], bars[int(0.95 * (len(bars) - 1))]
    rack = [f for f in frames if f["bar_px"] is not None and f["bar_px"] <= lo + 0.15 * (hi - lo)]
    ref = {k: med(f[k] for f in rack) for k in ("torso_len", "knee_l", "knee_r", "hip_y", "lean", "tilt")}
    for f in frames:
        f["h"] = None if f["bar_px"] is None else f["bar_px"] / ref["torso_len"]
    ref["h"] = med(f["h"] for f in rack)

    out = []
    for start, top, end in find_reps(frames):
        rep = frames[start:end + 1]
        t_start, t_top = frames[start]["t"], frames[top]["t"]
        press = [f for f in frames if t_start - PRE_PRESS_S <= f["t"] <= t_top and f["segment"] == frames[start]["segment"]]
        top_frames = [f for f in rep if f["h"] is not None and f["h"] >= frames[top]["h"] - 0.05]
        start_frames = [f for f in frames if t_start - PRE_PRESS_S <= f["t"] <= t_start and f["segment"] == frames[start]["segment"]]

        def knee_drop(side: str) -> float | None:
            vals = [f[f"knee_{side}"] for f in press if f[f"knee_{side}"] is not None]
            return None if not vals or ref[f"knee_{side}"] is None else ref[f"knee_{side}"] - min(smooth(vals))

        def lockout_time(side: str) -> float | None:
            return next((f["t"] for f in rep if f[f"elbow_{side}"] is not None and f[f"elbow_{side}"] >= ELBOW_LOCKOUT), None)

        # lowest bar position after the rep: until the next press starts or the shot ends
        after, j = [], end
        while j < len(frames) and frames[j]["segment"] == frames[end]["segment"] and (frames[j]["h"] is None or frames[j]["h"] <= H_RACK):
            if frames[j]["h"] is not None:
                after.append(frames[j]["h"])
            j += 1
        # peak extension of each arm; the weaker arm decides
        peaks = [max(v) for v in ([f[k] for f in rep if f[k] is not None] for k in ("elbow_l", "elbow_r")) if v]
        drops = [d for d in (knee_drop("l"), knee_drop("r")) if d is not None]
        hip_ys = [f["hip_y"] for f in press if f["hip_y"] is not None]
        leans = [f["lean"] - ref["lean"] for f in rep if f["lean"] is not None]
        t_l, t_r = lockout_time("l"), lockout_time("r")
        tilt_top = med(f["tilt"] for f in top_frames)
        tilt_start = med(f["tilt"] for f in start_frames)
        asym = med(abs(f["elbow_l"] - f["elbow_r"]) for f in top_frames if f["elbow_l"] is not None and f["elbow_r"] is not None)
        head = med(f["head_px"] for f in top_frames)
        asym_start = med(abs(f["elbow_l"] - f["elbow_r"]) for f in start_frames if f["elbow_l"] is not None and f["elbow_r"] is not None)

        torso_top = med(f["torso_len"] for f in top_frames)

        out.append({
            "h_start": med(f["h"] for f in start_frames),
            "torso_growth": None if torso_top is None else 100 * (torso_top / ref["torso_len"] - 1),
            "h_top": frames[top]["h"],
            "h_bottom": min(after) - ref["h"] if after else None,
            "elbow_top": min(peaks) if peaks else None,
            "head_margin": None if head is None else head / ref["torso_len"],
            "elbow_asym_top": asym,
            "elbow_asym_start": asym_start,
            "lockout_dt": None if t_l is None or t_r is None else abs(t_l - t_r),
            "tilt_change": None if tilt_top is None or ref["tilt"] is None else tilt_top - ref["tilt"],
            "tilt_start": tilt_start,
            "tilt_top": tilt_top,
            "knee_drop": max(drops) if drops else None,
            "hip_dip": None if not hip_ys or ref["hip_y"] is None else (max(smooth(hip_ys)) - ref["hip_y"]) / ref["torso_len"],
            "lean_max": max(leans, key=abs) if leans else None,
            "forearm_start": med(max((v for v in (f["forearm_l"], f["forearm_r"]) if v is not None), default=None) for f in start_frames),
            "t_up": t_top - t_start,
            "t_down": frames[end]["t"] - t_top,
        })

    # E_tilt, two-point version: wrist-line tilt at the start and at the top, compared with the
    # calibration repetition. The first repetition of the recording stands in for it.
    for rep in out:
        diffs = [abs(rep[k] - out[0][k]) for k in ("tilt_start", "tilt_top") if rep[k] is not None and out[0][k] is not None]
        rep["e_tilt"] = max(diffs) if diffs and rep is not out[0] else None
        rep["verdict"] = verdict(rep)
    return out


COLUMNS = [
    ("h_start", "h start", "{:+.2f}"),
    ("torso_growth", "tułów góra vs start [%]", "{:+.0f}"),
    ("h_top", "h góra", "{:.2f}"),
    ("h_bottom", "Δh dół", "{:+.2f}"),
    ("elbow_top", "łokieć max, słabsza ręka [°]", "{:.0f}"),
    ("head_margin", "nad głową [L]", "{:.2f}"),
    ("elbow_asym_top", "asym. łokci góra [°]", "{:.1f}"),
    ("elbow_asym_start", "asym. łokci start [°]", "{:.1f}"),
    ("lockout_dt", "Δt wyprostu [s]", "{:.2f}"),
    ("tilt_change", "Δ przechył [°]", "{:+.1f}"),
    ("e_tilt", "E_tilt [°]", "{:.1f}"),
    ("knee_drop", "ugięcie kolan [°]", "{:.1f}"),
    ("hip_dip", "opad bioder [L]", "{:.3f}"),
    ("lean_max", "Δ tułów [°]", "{:+.1f}"),
    ("forearm_start", "przedramię start [°]", "{:.1f}"),
    ("t_up", "góra [s]", "{:.2f}"),
    ("t_down", "dół [s]", "{:.2f}"),
]


def cell(value: float | None, fmt: str) -> str:
    if value is None:
        return "–"
    text = fmt.format(value)
    return text.lstrip("+-") if float(text) == 0 else text   # no "-0.00"


def main() -> None:
    parser = argparse.ArgumentParser(description="Wartości wskaźników błędów OHP na nagraniach wzorcowych i na własnym nagraniu.")
    parser.add_argument("--model", default="mediapipe_full",
                        help="Klucz modelu: mediapipe_full (domyślnie, jedyny wspólny dla wszystkich nagrań), mediapipe_heavy, mediapipe_lite.")
    args = parser.parse_args()

    print(f"Model: {args.model}. L = długość tułowia w pozycji startowej. Wartości względem pozycji startowej nagrania.")
    print("E_tilt: względem pierwszego powtórzenia nagrania. Ocena: błędy od kategorii C według progów z dokumentu.\n")
    print("| nagranie | ujęcie | powt. | " + " | ".join(label for _, label, _ in COLUMNS) + " | ocena |")
    print("| :--- | :--- | :---: | " + " | ".join(":---:" for _ in COLUMNS) + " | :--- |")
    skipped = []
    for video, folder, view in RECORDINGS:
        path = CACHE_ROOT / folder / f"{video}__{args.model}.csv.gz"
        if not path.exists():
            skipped.append(video)
            continue
        for i, rep in enumerate(analyse(path), start=1):
            cells = [cell(rep[key], fmt) for key, _, fmt in COLUMNS]
            print(f"| `{video}` | {view} | {i} | " + " | ".join(cells) + f" | {rep['verdict']} |")
    if skipped:
        print(f"\nPominięte (brak zapisanych punktów dla {args.model}): " + ", ".join(skipped))


if __name__ == "__main__":
    main()
