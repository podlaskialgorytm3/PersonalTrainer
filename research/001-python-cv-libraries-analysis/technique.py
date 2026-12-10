"""
Technique parameters computed from keypoints: joint angles per frame and a per-repetition summary.

Thresholds taken from the team docs:
- push-up body line: docs/adr/002-error-detection-push-ups (deviation from 180°: >10° partly wrong, >20° wrong)
- OHP leg drive:     docs/adr/000-exercises/over_head_press.md (knees below ~170°)
The remaining ones are first guesses and need calibration on more recordings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import pose_compare as pc


SMOOTH_FRAMES = 5            # rolling median, ~0.17 s at 30 FPS

PUSH_UP_DEPTH_MAX = 90       # elbow at the bottom
BODY_LINE_MAX = 10           # degrees away from a straight shoulder-hip-ankle line
PUSH_UP_KNEE_MIN = 160       # guess
OHP_KNEE_MIN = 170
OHP_HIP_DROP_MAX = 8         # % of torso length, guess - also catches a dip towards the camera
SHOULDER_TILT_MAX = 5        # degrees, guess
BAR_TILT_MAX = 7             # degrees, guess


def _point(df: pd.DataFrame, name: str) -> np.ndarray:
    """(N, 2) pixel coordinates, NaN where the model is not confident."""
    xy = pc._cols(df, name, ("x", "y")).copy()
    conf = np.nan_to_num(pc._cols(df, name, ("c",))[:, 0], nan=0.0)
    xy[conf < pc.MIN_KP_CONF] = np.nan
    return xy


def _angle3(df: pd.DataFrame, a: str, b: str, c: str) -> np.ndarray:
    return pc._angle(_point(df, a), _point(df, b), _point(df, c))


def _tilt(df: pd.DataFrame, part: str) -> np.ndarray:
    """Tilt of the left-right line in degrees. Positive = the person's LEFT side is higher."""
    left, right = _point(df, f"left_{part}"), _point(df, f"right_{part}")
    return np.degrees(np.arctan2(right[:, 1] - left[:, 1], np.abs(left[:, 0] - right[:, 0])))


def frame_metrics(df: pd.DataFrame, exercise: str, side: str) -> pd.DataFrame:
    """One column per parameter, one row per frame."""
    m: dict[str, np.ndarray] = {}
    if exercise == "push_up":
        shoulder, elbow, wrist, hip, knee, ankle, ear = (
            f"{side}_{p}" for p in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "ear")
        )
        m["lokiec"] = _angle3(df, shoulder, elbow, wrist)
        m["kolano"] = _angle3(df, hip, knee, ankle)
        m["biodro"] = _angle3(df, shoulder, hip, knee)
        m["glowa"] = _angle3(df, ear, shoulder, hip)
        s, h, a = _point(df, shoulder), _point(df, hip), _point(df, ankle)
        deviation = 180 - pc._angle(s, h, a)
        with np.errstate(invalid="ignore", divide="ignore"):
            line_y = s[:, 1] + (a[:, 1] - s[:, 1]) * (h[:, 0] - s[:, 0]) / (a[:, 0] - s[:, 0])
        # image y grows downwards: hips below the line = sagging (+), above = piked (-)
        m["linia_ciala"] = np.where(h[:, 1] >= line_y, deviation, -deviation)
    else:
        for pl, s in (("L", "left"), ("P", "right")):
            m[f"lokiec_{pl}"] = _angle3(df, f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist")
            m[f"bark_{pl}"] = _angle3(df, f"{s}_hip", f"{s}_shoulder", f"{s}_elbow")
            m[f"biodro_{pl}"] = _angle3(df, f"{s}_shoulder", f"{s}_hip", f"{s}_knee")
            m[f"kolano_{pl}"] = _angle3(df, f"{s}_hip", f"{s}_knee", f"{s}_ankle")
        m["przechyl_barkow"] = _tilt(df, "shoulder")
        m["przechyl_nadgarstkow"] = _tilt(df, "wrist")
    return pd.DataFrame(m, index=df.index)


def smooth(values: pd.DataFrame | pd.Series):
    return values.rolling(SMOOTH_FRAMES, center=True, min_periods=1).median()


def rep_table(df: pd.DataFrame, video: pc.VideoSpec, side: str, extension_offset: float) -> pd.DataFrame:
    """One row per counted repetition with the worst values seen in it and a list of problems."""
    elbow = pc.exercise_angle(df, video, side)
    _, ends = pc.count_reps_for(df, video, elbow, extension_offset=extension_offset)
    is_start, is_trigger = pc.rep_signals(df, video, elbow, extension_offset)
    m = smooth(frame_metrics(df, video.exercise, side))
    video_t = df["t"] + video.segments[0][0]

    hips = np.nanmean(np.stack([_point(df, "left_hip"), _point(df, "right_hip")]), axis=0)
    shoulders = np.nanmean(np.stack([_point(df, "left_shoulder"), _point(df, "right_shoulder")]), axis=0)
    torso = np.nanmedian(np.linalg.norm(shoulders - hips, axis=1))
    standing_hip_y = np.nanquantile(hips[:, 1], 0.2)

    rows, begin = [], 0
    for number, end in enumerate(ends, start=1):
        part = m.iloc[begin:end + 1]
        row = {"nr": number, "od_s": round(video_t.iloc[begin], 1), "do_s": round(video_t.iloc[end], 1)}
        problems = []
        if video.exercise == "push_up":
            line = part["linia_ciala"].dropna()
            worst = float(line.loc[line.abs().idxmax()]) if len(line) else np.nan
            row.update({
                "lokiec_dol": part["lokiec"].min(),
                "lokiec_gora": part["lokiec"].max(),
                "linia_ciala_max": worst,
                "biodro_min": part["biodro"].min(),
                "kolano_min": part["kolano"].min(),
                "glowa_min": part["glowa"].min(),
            })
            if row["lokiec_dol"] > PUSH_UP_DEPTH_MAX:
                problems.append("za plytko")
            if abs(worst) > BODY_LINE_MAX:
                problems.append("biodra opadaja" if worst > 0 else "biodra w gorze")
            if row["kolano_min"] < PUSH_UP_KNEE_MIN:
                problems.append("ugiete kolana")
        else:
            # the lockout moment and the half second before the bar leaves the start position
            triggers = np.flatnonzero(is_trigger[begin:end + 1])
            top = begin + int(triggers[0]) if len(triggers) else end
            starts = np.flatnonzero(is_start[begin:top + 1])
            drive_from = max(0, (begin + int(starts[-1]) if len(starts) else begin) - 15)
            if video.exercise == "ohp":
                # left-right balance is judged with the arms locked out overhead
                lockout = m.iloc[top:end + 1]
                lockout = lockout[(lockout["lokiec_L"] + lockout["lokiec_P"]) / 2 >= 150]
            else:
                # pull-up: judged at the top, while the head is above the bar
                lockout = part[is_trigger[begin:end + 1]]
            row.update({
                "lokiec_L_max": part["lokiec_L"].max(),
                "lokiec_P_max": part["lokiec_P"].max(),
                "barki_przechyl": lockout["przechyl_barkow"].median(),
                "nadgarstki_przechyl": lockout["przechyl_nadgarstkow"].median(),
            })
            if video.exercise == "ohp":
                drive = m.iloc[drive_from:top + 1]
                knees = drive[["kolano_L", "kolano_P"]].mean(axis=1)
                drop = 100 * (np.nanmax(hips[drive_from:top + 1, 1]) - standing_hip_y) / torso
                row.update({"kolano_przed_wycisnieciem": knees.min(), "biodra_w_dol_%": max(0.0, drop)})
                if row["kolano_przed_wycisnieciem"] < OHP_KNEE_MIN or row["biodra_w_dol_%"] > OHP_HIP_DROP_MAX:
                    problems.append("wybicie z nog")
            if abs(row["barki_przechyl"]) > SHOULDER_TILT_MAX:
                problems.append("wyzej " + ("lewy" if row["barki_przechyl"] > 0 else "prawy") + " bark")
            if abs(row["nadgarstki_przechyl"]) > BAR_TILT_MAX:
                problems.append("wyzej " + ("lewa" if row["nadgarstki_przechyl"] > 0 else "prawa") + " reka")
        row["uwagi"] = ", ".join(problems) or "ok"
        rows.append(row)
        begin = end + 1
    return pd.DataFrame(rows).round(1)


def near_side_only(row: pd.Series, side: str) -> pd.Series:
    """For drawing a side view: hides the occluded half of the body and the face (keeps the near ear)."""
    far = "left" if side == "right" else "right"
    row = row.copy()
    hidden = ["nose", "left_eye", "right_eye", f"{far}_ear"]
    hidden += [f"{far}_{p}" for p in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")]
    for name in hidden:
        row[f"{name}_c"] = 0.0
    return row
