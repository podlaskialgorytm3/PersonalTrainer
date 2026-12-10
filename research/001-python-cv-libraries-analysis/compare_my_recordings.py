"""
MediaPipe (Full, Heavy) vs RTMPose Lightweight vs YOLO11x-Pose on our own recordings (my_recordings/).

Usage (from this folder, with .venv active):
    python compare_my_recordings.py                  # measure the models one after another + report
    python compare_my_recordings.py --live push_up   # side-by-side preview (space = pause, q = quit)

Models and the rep counter come from pose_compare.py, technique parameters from technique.py.
MediaPipe and RTMPose run on CPU, YOLO11x on the Apple GPU. Results go to my_results/.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pose_compare as pc
import technique as tq


RECORDINGS_DIR = pc.SCRIPT_DIR / "my_recordings"
OUTPUT_DIR = pc.SCRIPT_DIR / "my_results"
pc.RESULTS_DIR = OUTPUT_DIR / "keypoints"   # keep the team's cached results untouched

YOLO_KEY = "yolo11x_gpu"
pc.MODELS_BY_KEY[YOLO_KEY] = pc.ModelSpec(YOLO_KEY, "YOLO11x-Pose (GPU)", "YOLO-Pose")
HEAVY_KEY = "mediapipe_heavy"
pc.MODELS_BY_KEY[HEAVY_KEY] = pc.ModelSpec(HEAVY_KEY, "MediaPipe Heavy", "MediaPipe")
pc.MediaPipeRunner.URLS["heavy"] = pc.MediaPipeRunner.URLS["full"].replace("_full", "_heavy")
MODEL_KEYS = ["mediapipe_full", HEAVY_KEY, "rtmpose_lightweight", YOLO_KEY]
COLORS_BGR = {"mediapipe_full": (224, 125, 37), HEAVY_KEY: (200, 60, 200), "rtmpose_lightweight": (0, 150, 242), YOLO_KEY: (60, 180, 40)}
COLORS_PLOT = {"mediapipe_full": "#257de0", HEAVY_KEY: "#c83cc8", "rtmpose_lightweight": "#f29600", YOLO_KEY: "#28a03c"}
RELAX = 15  # second rep count: elbow extension thresholds lowered by this many degrees


class YoloGpuRunner(pc.YoloRunner):
    """The same runner as in pose_compare.py, but on the Apple GPU instead of CPU."""

    def __init__(self):
        super().__init__("yolo11x-pose.pt")
        model = self._model
        self._model = lambda frame, **kwargs: model(frame, **{**kwargs, "device": "mps"})


_create_cpu_runner = pc.create_runner
_own_runners = {YOLO_KEY: YoloGpuRunner, HEAVY_KEY: lambda: pc.MediaPipeRunner("heavy")}
pc.create_runner = lambda key: _own_runners[key]() if key in _own_runners else _create_cpu_runner(key)


@dataclass(frozen=True)
class MyVideo(pc.VideoSpec):
    @property
    def path(self) -> Path:
        return RECORDINGS_DIR / f"{self.key}.mp4"


def _video(key: str, exercise: str, start: float, end: float, side: str, reps: int) -> MyVideo:
    return MyVideo(key=key, exercise=exercise, url="", segments=((start, end),), view=key, side=side, true_reps=reps)


# start / end (seconds) cut off walking up to the camera and putting things away.
# true_reps was counted by hand from the frames - correct it here if it is wrong.
VIDEOS = [
    _video("push_up", "push_up", 7.0, 27.3, "auto", 11),
    _video("ohp", "ohp", 12.0, 41.0, "both", 9),
    _video("pull_up_front", "pull_up", 0.0, 12.9, "both", 5),
    _video("pull_up_back", "pull_up", 0.0, 8.7, "both", 3),
    _video("pull_up_front_wrong", "pull_up", 0.0, 1.6, "both", 1),
]
VIDEOS_BY_KEY = {v.key: v for v in VIDEOS}


# ---------------------------------------------------------------------------
# Measurement + report
# ---------------------------------------------------------------------------

def measure(videos: list[MyVideo], overwrite: bool) -> dict[tuple[str, str], pd.DataFrame]:
    """Runs one model at a time, without a window, so the timings do not disturb each other."""
    results = {}
    for video in videos:
        for key in MODEL_KEYS:
            print(f"[RUN] {video.key:22s} {pc.MODELS_BY_KEY[key].label} ...", flush=True)
            results[(video.key, key)] = pc.extract(video, key, overwrite=overwrite)
    return results


def report(videos: list[MyVideo], results: dict[tuple[str, str], pd.DataFrame]) -> None:
    rows, angles, sides = [], {}, {}
    for video in videos:
        dfs = [results[(video.key, k)] for k in MODEL_KEYS]
        side = pc.pick_side(dfs) if video.side == "auto" else "both"
        sides[video.key] = side
        for key, df in zip(MODEL_KEYS, dfs):
            angle = pc.exercise_angle(df, video, side)
            angles[(video.key, key)] = angle
            lat = pc.latency_stats(df)
            rows.append({
                "nagranie": video.key,
                "model": pc.MODELS_BY_KEY[key].label,
                "mediana ms": round(lat["latency_median_ms"], 1),
                "p95 ms": round(lat["latency_p95_ms"], 1),
                "FPS": round(lat["fps"]),
                "reka widoczna %": round(100 * angle.notna().mean(), 1),
                "szum °": round(pc.jitter(angle), 2),
                "powt. recznie": video.true_reps,
                "powt. (progi docs)": pc.count_reps_for(df, video, angle)[0],
                f"powt. (-{RELAX}°)": pc.count_reps_for(df, video, angle, extension_offset=RELAX)[0],
                "powt. wygladzone": pc.count_reps_for(df, video, tq.smooth(angle), extension_offset=RELAX)[0],
            })

    table = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(exist_ok=True)
    table.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    print("\n" + table.to_string(index=False))

    fig, axes = plt.subplots(len(videos), 1, figsize=(11, 2.6 * len(videos)), squeeze=False)
    for ax, video in zip(axes[:, 0], videos):
        for key in MODEL_KEYS:
            df = results[(video.key, key)]
            ax.plot(df["t"], angles[(video.key, key)], color=COLORS_PLOT[key], label=pc.MODELS_BY_KEY[key].label)
        ax.set_title(f"{video.key} (recznie: {video.true_reps} powt., strona: {sides[video.key]})", loc="left")
        ax.set_ylim(0, 185)
        ax.set_ylabel("kąt łokcia [°]")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="lower right")
    axes[-1, 0].set_xlabel("czas od początku fragmentu [s]")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "elbow_angles.png", dpi=110)
    plt.close(fig)
    print(f"\n[SAVED] {OUTPUT_DIR / 'summary.csv'}\n[SAVED] {OUTPUT_DIR / 'elbow_angles.png'}")
    for video in videos:
        technique_report(video, {k: results[(video.key, k)] for k in MODEL_KEYS}, sides[video.key])


def technique_report(video: MyVideo, dfs: dict[str, pd.DataFrame], side: str) -> None:
    """Per-rep table (CSV for every model, MediaPipe printed) and a plot of all parameters over time."""
    tables = []
    for key, df in dfs.items():
        table = tq.rep_table(df, video, side, RELAX)
        table.insert(0, "model", pc.MODELS_BY_KEY[key].label)
        tables.append(table)
    pd.concat(tables).to_csv(OUTPUT_DIR / f"reps_{video.key}.csv", index=False)
    print(f"\n=== {video.key}: powtorzenia wg MediaPipe ===")
    print(tables[0].drop(columns="model").to_string(index=False))

    metrics = {k: tq.smooth(tq.frame_metrics(df, video.exercise, side)) for k, df in dfs.items()}
    names = list(metrics[MODEL_KEYS[0]].columns)
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.1 * len(names)), sharex=True, squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        for key, df in dfs.items():
            ax.plot(df["t"] + video.segments[0][0], metrics[key][name], color=COLORS_PLOT[key],
                    label=pc.MODELS_BY_KEY[key].label, linewidth=1.2)
        ax.set_title(f"{name} [°]", loc="left")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    axes[-1, 0].set_xlabel("czas w nagraniu [s]")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"angles_{video.key}.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Live preview
# ---------------------------------------------------------------------------

class LiveModel:
    """One model in the preview: inference, current elbow angle and a running rep count."""

    def __init__(self, key: str, video: MyVideo):
        self.key, self.video = key, video
        self.runner = pc.create_runner(key)
        self.rows: list[dict] = []
        self.starts: list[bool] = []
        self.triggers: list[bool] = []
        self.side_conf = {"left": 0.0, "right": 0.0}

    def step(self, frame: np.ndarray, t_s: float) -> tuple[pd.Series, dict, float, int, str]:
        pose, latency = self.runner.infer(frame, int(round(t_s * 1000)))
        row = {"detected": pose is not None, "latency_ms": latency}
        for i, name in enumerate(pc.COCO_KEYPOINTS):
            row[f"{name}_x"] = pose.xy[i, 0] if pose else np.nan
            row[f"{name}_y"] = pose.xy[i, 1] if pose else np.nan
            row[f"{name}_c"] = pose.conf[i] if pose else 0.0
        self.rows.append(row)
        df = pd.DataFrame([row])

        side = "both"
        if self.video.side == "auto":
            for s in self.side_conf:
                self.side_conf[s] += sum(float(row[f"{s}_{p}_c"]) for p in ("shoulder", "elbow", "wrist"))
            side = max(self.side_conf, key=self.side_conf.get)

        angle = pc.exercise_angle(df, self.video, side)
        start, trigger = pc.rep_signals(df, self.video, angle, extension_offset=RELAX)
        self.starts.append(bool(start[0]))
        self.triggers.append(bool(trigger[0]))
        reps = pc.count_reps(np.array(self.starts), np.array(self.triggers))[0]
        median_ms = float(np.median([r["latency_ms"] for r in self.rows[-30:]]))
        recent = tq.frame_metrics(pd.DataFrame(self.rows[-tq.SMOOTH_FRAMES:]), self.video.exercise, side)
        return pd.Series(row), recent.median().to_dict(), median_ms, reps, side


def draw_panel(frame: np.ndarray, key: str, exercise: str, size: tuple[int, int],
               row: pd.Series, values: dict, ms: float, reps: int, side: str) -> np.ndarray:
    side_view = exercise == "push_up"
    shown = tq.near_side_only(row, side) if side_view else row
    panel = cv2.resize(pc.draw_skeleton(frame, shown, COLORS_BGR[key]), size, interpolation=cv2.INTER_AREA)
    scale = size[0] / frame.shape[1]

    def text(label: str, org: tuple[int, int], color=(255, 255, 255), font=0.55):
        # solid background: an outline drawn with a thicker pen does not line up in OpenCV 5
        (width, height), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
        cv2.rectangle(panel, (org[0] - 3, org[1] - height - 4), (org[0] + width + 3, org[1] + base), (0, 0, 0), -1)
        cv2.putText(panel, label, org, cv2.FONT_HERSHEY_SIMPLEX, font, color, 1, cv2.LINE_AA)

    # angle value next to its joint
    if side_view:
        joints = [(f"{side}_elbow", "lokiec"), (f"{side}_hip", "biodro"), (f"{side}_knee", "kolano")]
    else:
        joints = [(f"{s}_{j}", f"{n}_{p}") for s, p in (("left", "L"), ("right", "P"))
                  for j, n in (("elbow", "lokiec"), ("knee", "kolano"))]
    for joint, name in joints:
        value = values.get(name, np.nan)
        if row[f"{joint}_c"] >= pc.MIN_KP_CONF and not np.isnan(value):
            text(f"{value:.0f}", (int(row[f"{joint}_x"] * scale) + 8, int(row[f"{joint}_y"] * scale) - 8))

    def fmt(name: str) -> str:
        value = values.get(name, np.nan)
        return "--" if np.isnan(value) else f"{value:.0f}"

    lines = [pc.MODELS_BY_KEY[key].label, f"powtorzenia: {reps}   {ms:.0f} ms"]
    if side_view:
        line = values.get("linia_ciala", np.nan)
        where = "" if np.isnan(line) or abs(line) <= tq.BODY_LINE_MAX else (" opadaja" if line > 0 else " w gorze")
        lines += [f"lokiec {fmt('lokiec')}  kolano {fmt('kolano')}", f"biodro {fmt('biodro')}  glowa {fmt('glowa')}",
                  "linia ciala " + ("--" if np.isnan(line) else f"{abs(line):.0f}{where}")]
    else:
        lines += [f"lokiec L {fmt('lokiec_L')}  P {fmt('lokiec_P')}", f"bark   L {fmt('bark_L')}  P {fmt('bark_P')}",
                  f"kolano L {fmt('kolano_L')}  P {fmt('kolano_P')}"]
        for label, name in (("barki", "przechyl_barkow"), ("rece", "przechyl_nadgarstkow")):
            value = values.get(name, np.nan)
            higher = "" if np.isnan(value) or abs(value) < 2 else (" wyzej L" if value > 0 else " wyzej P")
            lines.append(f"{label}: " + ("--" if np.isnan(value) else f"{abs(value):.0f}{higher}"))
    for i, label in enumerate(lines):
        text(label, (10, 24 + 24 * i), COLORS_BGR[key] if i == 0 else (255, 255, 255), 0.6)
    return panel


def arrange(panels: list[np.ndarray], portrait: bool) -> np.ndarray:
    """Portrait: one row. Landscape: 2x2 grid."""
    if portrait:
        return np.hstack(panels)
    return np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])


def live(video: MyVideo) -> None:
    models = [LiveModel(k, video) for k in MODEL_KEYS]
    window = f"{video.key}  |  spacja = pauza, q = wyjscie"
    try:
        for _, _, t_s, frame in pc.iter_segment_frames(video):
            h, w = frame.shape[:2]
            portrait = h > w
            size = (int(w * 680 / h), 680) if portrait else (720, int(h * 720 / w))
            panels = [draw_panel(frame, m.key, video.exercise, size, *m.step(frame, t_s)) for m in models]
            cv2.imshow(window, arrange(panels, portrait))
            pressed = cv2.waitKey(1) & 0xFF
            if pressed == ord(" "):
                pressed = cv2.waitKey(0) & 0xFF
            if pressed == ord("q"):
                return
        print("Koniec nagrania - wcisnij dowolny klawisz w oknie.")
        cv2.waitKey(0)
    finally:
        for m in models:
            m.runner.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="MediaPipe Full/Heavy vs RTMPose vs YOLO11x na własnych nagraniach.")
    parser.add_argument("--live", choices=list(VIDEOS_BY_KEY), help="Podgląd obok siebie dla jednego nagrania.")
    parser.add_argument("--videos", nargs="+", choices=list(VIDEOS_BY_KEY), help="Które nagrania zmierzyć (domyślnie wszystkie).")
    parser.add_argument("--overwrite", action="store_true", help="Przelicz od nowa (np. po zmianie start/end).")
    args = parser.parse_args()

    if args.live:
        live(VIDEOS_BY_KEY[args.live])
        return
    videos = [VIDEOS_BY_KEY[k] for k in args.videos] if args.videos else VIDEOS
    report(videos, measure(videos, args.overwrite))


if __name__ == "__main__":
    main()
