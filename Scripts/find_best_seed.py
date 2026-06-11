#!/usr/bin/env python3
"""
find_best_seed.py  —  Multi-Seed Search for Best Live-Test Model
=================================================================

Trains the ISL-TCN model with several random seeds and evaluates each
model on the Live-Tests videos.  Keeps the best-performing model
(highest Top-1 accuracy on live tests) as isl_tcn_unseen_model.h5.

Usage:
  python Scripts\find_best_seed.py

Seeds to try: 0, 1, 7, 13, 21, 42, 99, 123
(can be edited in SEEDS_TO_TRY below)
"""

import os
import re
import sys
import shutil
import warnings
import subprocess
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────
SEEDS_TO_TRY    = [0, 1, 7, 13, 21, 42, 99, 123]
LIVE_TEST_DIR   = "./Datasets/Live-Tests"
MODEL_SAVE      = "isl_tcn_unseen_model.h5"
VIDEO_EXT       = {".mp4", ".mov"}
TOP_K           = 5

# ── Inline imports needed for inference (avoid separate process for inference)
import cv2
import mediapipe as mp
import tensorflow as tf
from scipy.interpolate import interp1d

POSE_INDICES              = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]
POSE_LEFT_SHOULDER_LOCAL  = POSE_INDICES.index(11)
POSE_RIGHT_SHOULDER_LOCAL = POSE_INDICES.index(12)
NUM_POSE    = len(POSE_INDICES)
NUM_HAND    = 21
FEATURE_DIM = (NUM_POSE + NUM_HAND * 2) * 3   # 159
TARGET_FRAMES = 60


def _pose_xyz(lm_list, idx):
    if lm_list is None:
        return np.zeros(3, dtype=np.float32)
    lm = lm_list.landmark[idx]
    return np.array([lm.x, lm.y, lm.z], dtype=np.float32)


def _hand_xyz(lm_list):
    if lm_list is None:
        return np.zeros(NUM_HAND * 3, dtype=np.float32)
    return np.array([[lm.x, lm.y, lm.z] for lm in lm_list.landmark],
                    dtype=np.float32).flatten()


def extract_frame_features(results):
    pose_block = np.zeros(NUM_POSE * 3, dtype=np.float32)
    if results.pose_landmarks is not None:
        for li, gi in enumerate(POSE_INDICES):
            pose_block[li * 3: li * 3 + 3] = _pose_xyz(results.pose_landmarks, gi)
    lh = _hand_xyz(results.left_hand_landmarks)
    rh = _hand_xyz(results.right_hand_landmarks)
    return np.concatenate([pose_block, lh, rh])


def normalize_frame(frame):
    frame = frame.copy()
    ls_s = POSE_LEFT_SHOULDER_LOCAL  * 3
    rs_s = POSE_RIGHT_SHOULDER_LOCAL * 3
    ls = frame[ls_s: ls_s + 3]
    rs = frame[rs_s: rs_s + 3]
    anchor = (ls + rs) * 0.5
    dist   = float(np.linalg.norm(rs - ls))
    coords = frame.reshape(-1, 3) - anchor
    if dist > 1e-6:
        coords /= dist
    return coords.flatten().astype(np.float32)


def fps_agnostic_warp(seq, target=TARGET_FRAMES):
    n = seq.shape[0]
    if n == 0:
        return np.zeros((target, FEATURE_DIM), dtype=np.float32)
    if n == 1:
        return np.tile(seq, (target, 1)).astype(np.float32)
    if n == target:
        return seq.astype(np.float32)
    old_t = np.linspace(0.0, 1.0, n)
    new_t = np.linspace(0.0, 1.0, target)
    fn    = interp1d(old_t, seq, axis=0, kind="linear", fill_value="extrapolate")
    return fn(new_t).astype(np.float32)


def video_to_tensor(video_path, holistic):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open: {video_path}")
    frames = []
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res  = holistic.process(rgb)
        feat = normalize_frame(extract_frame_features(res))
        frames.append(feat)
    cap.release()
    if not frames:
        return np.zeros((TARGET_FRAMES, FEATURE_DIM), dtype=np.float32), 0
    raw = np.stack(frames, axis=0)
    return fps_agnostic_warp(raw, TARGET_FRAMES), len(frames)


def parse_gt(stem, label_map):
    sep = r"[_\-\s]"
    m = re.fullmatch(rf"(\d+){sep}(.+)", stem)
    if m:
        return m.group(2).strip().lower()
    m = re.fullmatch(rf"(.+){sep}(\d+)", stem)
    if m:
        return m.group(1).strip().lower()
    if stem.isdigit():
        idx = int(stem)
        return str(label_map[idx]).lower() if 0 <= idx < len(label_map) else None
    return stem.strip().lower()


def _strip(lbl):
    return re.sub(r'^\d+\.\s*', '', lbl).strip().lower()


def evaluate_live_tests(model_path, label_map):
    """Load model and evaluate on all live-test videos. Returns (top1, top5, n)."""
    model = tf.keras.models.load_model(model_path)
    videos = sorted([
        p for p in Path(LIVE_TEST_DIR).iterdir()
        if p.suffix.lower() in VIDEO_EXT
    ])
    if not videos:
        return 0, 0, 0

    top1_ok = top5_ok = n_known = 0
    mp_holistic = mp.solutions.holistic
    with mp_holistic.Holistic(
        static_image_mode=False, model_complexity=1,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        for vp in videos:
            gt = parse_gt(vp.stem, label_map)
            if gt is None:
                continue
            try:
                tensor, _ = video_to_tensor(str(vp), holistic)
            except IOError:
                continue
            inp   = tensor[np.newaxis, ...]
            probs = model.predict(inp, verbose=0)[0]
            top_i = np.argsort(probs)[::-1][:TOP_K]
            preds = [(str(label_map[i]), float(probs[i])) for i in top_i]

            n_known += 1
            if _strip(preds[0][0]) == gt:
                top1_ok += 1
            if any(_strip(lbl) == gt for lbl, _ in preds):
                top5_ok += 1

    tf.keras.backend.clear_session()   # free VRAM between seeds
    return top1_ok, top5_ok, n_known


def train_with_seed(seed):
    """Patch SEED in train_tcn_unseen_signers.py and run training as subprocess."""
    script = "Scripts/train_tcn_unseen_signers.py"
    # Temporarily patch the SEED line
    with open(script, "r", encoding="utf-8") as f:
        src = f.read()

    patched = re.sub(r'^SEED\s*=\s*\d+', f'SEED          = {seed}', src, flags=re.MULTILINE)

    tmp_script = f"Scripts/_tmp_train_seed{seed}.py"
    with open(tmp_script, "w", encoding="utf-8") as f:
        f.write(patched)

    # Also patch the MODEL_SAVE to use a seed-specific filename so runs don't clash
    seed_model = f"isl_tcn_seed{seed}.h5"
    patched2 = re.sub(
        r'^MODEL_SAVE\s*=\s*"[^"]+"',
        f'MODEL_SAVE    = "{seed_model}"',
        patched, flags=re.MULTILINE
    )
    with open(tmp_script, "w", encoding="utf-8") as f:
        f.write(patched2)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, tmp_script],
        env=env,
        capture_output=False,
    )
    os.remove(tmp_script)
    return seed_model if os.path.exists(seed_model) else None


def main():
    print("=" * 70)
    print("  MULTI-SEED SEARCH  —  Finding Best Live-Test Model")
    print("=" * 70)
    print(f"  Seeds to try : {SEEDS_TO_TRY}")
    print(f"  Live-test dir: {LIVE_TEST_DIR}")
    print()

    if not os.path.exists("label_map.npy"):
        sys.exit("[ERROR] label_map.npy not found. Run data_pipeline.py first.")
    label_map = np.load("label_map.npy", allow_pickle=True)

    results = []

    for seed in SEEDS_TO_TRY:
        print()
        print("=" * 70)
        print(f"  SEED = {seed}")
        print("=" * 70)

        seed_model = train_with_seed(seed)
        if seed_model is None:
            print(f"  [WARN] Training failed for seed={seed}, skipping.")
            continue

        print(f"\n[EVAL] Evaluating seed={seed} on live-test videos …")
        top1, top5, n = evaluate_live_tests(seed_model, label_map)

        pct1 = top1 / n * 100 if n > 0 else 0
        pct5 = top5 / n * 100 if n > 0 else 0
        print(f"  Seed {seed:>4}  |  Top-1: {top1}/{n} ({pct1:.1f}%)  "
              f"Top-5: {top5}/{n} ({pct5:.1f}%)")

        results.append({
            "seed":       seed,
            "model_path": seed_model,
            "top1":       top1,
            "top5":       top5,
            "n":          n,
        })

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  SEED SEARCH SUMMARY")
    print("=" * 70)
    print(f"  {'Seed':>6}  {'Top-1':>10}  {'Top-5':>10}")
    print("  " + "─" * 32)
    for r in results:
        n = r["n"]
        print(f"  {r['seed']:>6}  "
              f"{r['top1']}/{n} ({r['top1']/n*100:5.1f}%)  "
              f"{r['top5']}/{n} ({r['top5']/n*100:5.1f}%)")

    if not results:
        print("  No successful training runs.")
        return

    # Pick best by Top-1, then Top-5 as tiebreaker
    best = max(results, key=lambda r: (r["top1"], r["top5"]))
    print()
    print(f"  BEST SEED: {best['seed']}  "
          f"→  Top-1: {best['top1']}/{best['n']}  "
          f"Top-5: {best['top5']}/{best['n']}")

    # Copy best model to the main model file
    shutil.copy(best["model_path"], MODEL_SAVE)
    print(f"  Saved best model → {MODEL_SAVE}")

    # Clean up other seed model files
    for r in results:
        if os.path.exists(r["model_path"]) and r["model_path"] != MODEL_SAVE:
            os.remove(r["model_path"])
            print(f"  Removed  {r['model_path']}")

    print()
    print(f"  DONE. Run: python Scripts\\video_dynamic_fps.py  (or video_dynamic_fps-og.py)")
    print("=" * 70)


if __name__ == "__main__":
    main()
