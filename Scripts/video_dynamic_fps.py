#!/usr/bin/env python3
"""
video_dynamic_fps.py  —  FPS-Agnostic ISL Inference on Unseen Signer Videos
============================================================================

Takes a directory of test videos whose filenames follow a number-label scheme
(e.g. "042_hello.mp4", "hello_042.mov", or plain "042.mp4") and produces:
  • A terminal report of Top-5 predictions per video.
  • An annotated video playback window with confidence bars and ground truth.
  • A final summary table showing per-video prediction accuracy.

Key design decisions
--------------------
  FPS-agnostic interpolation
      The entire variable-length frame buffer is collected first, then mapped
      to exactly 60 frames via linear interpolation over normalised timestamps
      [0, 1].  The original capture FPS is never queried — the same 30-FPS
      or 60-FPS (or irregular) video will produce the same 60-frame tensor.

  Identical normalisation
      Applies the exact same shoulder-scale spatial normalisation used in
      data_pipeline.py so there is no train/inference mismatch.

  Filename parsing
      Supported stems: "<number>_<word>",  "<word>_<number>",  "<number>"
      For plain number stems the label_map.npy index is used.

Activation & Usage
------------------
  1. Activate the virtual environment:
     Windows: .\\venv\\Scripts\\activate
     Linux/Mac: source venv/bin/activate
  2. Run the script (terminal-only by default, all videos processed):
     python video_dynamic_fps.py
     python video_dynamic_fps.py --input_dir ./my_test_clips --top_k 3
     python video_dynamic_fps.py --display          # enable video popup window

Author  : Generated for the ISL Recognition Project
Requires: tensorflow>=2.13, mediapipe, opencv-python, numpy, scipy
"""

import argparse
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from scipy.interpolate import interp1d

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════════
#  DEFAULT CONFIGURATION  (override via CLI arguments)
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_MODEL_PATH    = "isl_tcn_unseen_model.h5"
DEFAULT_LABEL_MAP     = "label_map.npy"
DEFAULT_INPUT_DIR     = "./Datasets/Live-test-2"
DEFAULT_TARGET_FRAMES = 60
DEFAULT_TOP_K         = 5
DEFAULT_VIDEO_EXT     = {".mp4", ".mov"}

# ── Pose indices — MUST be identical to data_pipeline.py ─────────────────────
POSE_INDICES = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]

POSE_LEFT_SHOULDER_LOCAL  = POSE_INDICES.index(11)  # → 3
POSE_RIGHT_SHOULDER_LOCAL = POSE_INDICES.index(12)  # → 4

NUM_POSE    = len(POSE_INDICES)   # 11
NUM_HAND    = 21
FEATURE_DIM = (NUM_POSE + NUM_HAND * 2) * 3   # 159

# ── MediaPipe settings ────────────────────────────────────────────────────────
MP_MODEL_COMPLEXITY      = 1
MP_MIN_DETECT_CONFIDENCE = 0.5
MP_MIN_TRACK_CONFIDENCE  = 0.5

# ── Display constants ─────────────────────────────────────────────────────────
PANEL_WIDTH        = 400
PANEL_MARGIN       = 12
ROW_HEIGHT         = 58
HEADER_HEIGHT      = 38
PANEL_ALPHA        = 0.70        # overlay transparency

COLOUR_GOLD        = (0,   200, 255)   # BGR — top prediction
COLOUR_SECONDARY   = (180, 130, 60)    # BGR — predictions 2–5
COLOUR_GREEN_GT    = (50,  220, 80)    # BGR — correct ground-truth label
COLOUR_TEXT        = (230, 230, 230)   # BGR — general text
COLOUR_HEADER      = (255, 210, 50)    # BGR — header text
COLOUR_BG          = (18,  18,  18)    # BGR — panel background


# ═══════════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION  (mirrors data_pipeline.py exactly)
# ═══════════════════════════════════════════════════════════════════════════════

def _pose_xyz(lm_list, global_idx: int) -> np.ndarray:
    """Return (x,y,z) for a pose landmark; zeros when not detected."""
    if lm_list is None:
        return np.zeros(3, dtype=np.float32)
    lm = lm_list.landmark[global_idx]
    return np.array([lm.x, lm.y, lm.z], dtype=np.float32)


def _hand_xyz(lm_list) -> np.ndarray:
    """Return flattened (63,) array for a hand; zeros when not detected."""
    if lm_list is None:
        return np.zeros(NUM_HAND * 3, dtype=np.float32)
    return np.array(
        [[lm.x, lm.y, lm.z] for lm in lm_list.landmark],
        dtype=np.float32
    ).flatten()


def extract_frame_features(results) -> np.ndarray:
    """Assemble the 159-element feature vector from a MediaPipe Holistic result."""
    pose_block = np.zeros(NUM_POSE * 3, dtype=np.float32)
    if results.pose_landmarks is not None:
        for local_i, global_i in enumerate(POSE_INDICES):
            pose_block[local_i * 3: local_i * 3 + 3] = _pose_xyz(
                results.pose_landmarks, global_i
            )
    lh_block = _hand_xyz(results.left_hand_landmarks)
    rh_block = _hand_xyz(results.right_hand_landmarks)
    return np.concatenate([pose_block, lh_block, rh_block])   # (159,)


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """
    Apply the same two-step shoulder-scale normalisation used during training:
      1. Subtract mid-shoulder anchor from all coordinates.
      2. Divide by Euclidean shoulder width.

    If shoulder distance is negligible (pose not detected), only centering
    is applied so the function never divides by zero.
    """
    frame = frame.copy()
    ls_s = POSE_LEFT_SHOULDER_LOCAL  * 3   # byte offset  9
    rs_s = POSE_RIGHT_SHOULDER_LOCAL * 3   # byte offset 12

    ls = frame[ls_s: ls_s + 3]
    rs = frame[rs_s: rs_s + 3]

    anchor = (ls + rs) * 0.5
    dist   = float(np.linalg.norm(rs - ls))

    coords = frame.reshape(-1, 3) - anchor     # centering
    if dist > 1e-6:
        coords /= dist                         # scaling

    return coords.flatten().astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
#  FPS-AGNOSTIC SEQUENCE INTERPOLATION
# ═══════════════════════════════════════════════════════════════════════════════

def fps_agnostic_warp(seq: np.ndarray, target: int = DEFAULT_TARGET_FRAMES) -> np.ndarray:
    """
    Warp a variable-length (N, 159) skeleton sequence to exactly
    (target, 159) using linear interpolation over normalised time [0, 1].

    This operation is completely FPS-agnostic: the original capture frame
    rate is never used.  A 30-FPS video and a 60-FPS video of the same
    sign at the same real-world speed produce identical output tensors.

    Parameters
    ----------
    seq    : np.ndarray, shape (N, FEATURE_DIM)
    target : int, default 60

    Returns
    -------
    np.ndarray, shape (target, FEATURE_DIM), dtype float32
    """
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


# ═══════════════════════════════════════════════════════════════════════════════
#  VIDEO BUFFER → 60-FRAME TENSOR
# ═══════════════════════════════════════════════════════════════════════════════

def video_to_tensor(video_path: str,
                    holistic,
                    target_frames: int = DEFAULT_TARGET_FRAMES
                    ) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Decode all frames of a video, extract normalised skeleton features,
    and interpolate to target_frames.

    Parameters
    ----------
    video_path    : str
    holistic      : mp.solutions.holistic.Holistic (shared context)
    target_frames : int

    Returns
    -------
    tensor  : np.ndarray, shape (target_frames, FEATURE_DIM), float32
    bgr_frames : list[np.ndarray] — raw BGR frames for replay overlay
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    skeleton_frames: list[np.ndarray] = []
    bgr_frames:      list[np.ndarray] = []

    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        bgr_frames.append(bgr)
        rgb     = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)
        feat    = extract_frame_features(results)
        feat    = normalize_frame(feat)
        skeleton_frames.append(feat)

    cap.release()

    if not skeleton_frames:
        tensor = np.zeros((target_frames, FEATURE_DIM), dtype=np.float32)
        return tensor, bgr_frames

    raw_seq = np.stack(skeleton_frames, axis=0)           # (N, 159)
    tensor  = fps_agnostic_warp(raw_seq, target_frames)   # (60, 159)
    return tensor, bgr_frames


# ═══════════════════════════════════════════════════════════════════════════════
#  FILENAME LABEL PARSER
# ═══════════════════════════════════════════════════════════════════════════════

def parse_true_label(stem: str,
                     label_map: np.ndarray) -> Optional[str]:
    """
    Extract the ground-truth label from a video filename stem.

    Supported formats:
      "042_hello"    →  "hello"
      "042-hello"    →  "hello"
      "hello_042"    →  "hello"
      "hello-042"    →  "hello"
      "042"          →  label_map[42]   (if in range)
      "hello"        →  "hello"         (treated as label directly)

    Parameters
    ----------
    stem      : str         — filename without extension, e.g. "042_hello"
    label_map : np.ndarray  — array of class names indexed by integer

    Returns
    -------
    str or None
    """
    sep = r"[_\-\s]"

    # Pattern A: digits [sep] word(s)
    m = re.fullmatch(rf"(\d+){sep}(.+)", stem)
    if m:
        return m.group(2).strip().lower()

    # Pattern B: word(s) [sep] digits
    m = re.fullmatch(rf"(.+){sep}(\d+)", stem)
    if m:
        return m.group(1).strip().lower()

    # Pattern C: plain integer → look up in label map
    if stem.isdigit():
        idx = int(stem)
        if 0 <= idx < len(label_map):
            return str(label_map[idx]).lower()
        return None

    # Pattern D: plain word — assume it IS the label
    return stem.strip().lower()


# ═══════════════════════════════════════════════════════════════════════════════
#  OVERLAY RENDERING
# ═══════════════════════════════════════════════════════════════════════════════

def draw_prediction_panel(frame:       np.ndarray,
                          top_preds:   list[tuple[str, float]],
                          true_label:  Optional[str],
                          video_name:  str) -> np.ndarray:
    """
    Render a semi-transparent prediction panel on the right side of the frame.

    Shows:
      • Header with video name
      • Top-K predictions with labelled confidence bars
      • Ground-truth label (if known), highlighted green when correct

    Parameters
    ----------
    frame      : np.ndarray   BGR image
    top_preds  : list of (label_str, confidence_float)
    true_label : str or None
    video_name : str

    Returns
    -------
    np.ndarray — annotated BGR frame
    """
    h, w = frame.shape[:2]
    n_rows    = len(top_preds)
    panel_h   = HEADER_HEIGHT + n_rows * ROW_HEIGHT + PANEL_MARGIN * 2 + 20
    panel_x1  = max(0, w - PANEL_WIDTH - PANEL_MARGIN)
    panel_y1  = PANEL_MARGIN
    panel_x2  = w - PANEL_MARGIN
    panel_y2  = panel_y1 + panel_h

    # ── Background overlay ────────────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2),
                  COLOUR_BG, thickness=-1)
    cv2.addWeighted(overlay, PANEL_ALPHA, frame, 1.0 - PANEL_ALPHA, 0, frame)

    # ── Thin border ───────────────────────────────────────────────────────────
    cv2.rectangle(frame, (panel_x1, panel_y1), (panel_x2, panel_y2),
                  (80, 80, 80), thickness=1)

    # ── Header ────────────────────────────────────────────────────────────────
    cv2.putText(frame,
                f"ISL TOP-{len(top_preds)} PREDICTIONS",
                (panel_x1 + 10, panel_y1 + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, COLOUR_HEADER, 2,
                cv2.LINE_AA)

    # ── Divider line ──────────────────────────────────────────────────────────
    div_y = panel_y1 + HEADER_HEIGHT
    cv2.line(frame, (panel_x1 + 6, div_y), (panel_x2 - 6, div_y),
             (80, 80, 80), 1)

    # ── Prediction rows ───────────────────────────────────────────────────────
    bar_max_w = PANEL_WIDTH - 20
    for rank, (label, conf) in enumerate(top_preds):
        row_y    = div_y + PANEL_MARGIN + rank * ROW_HEIGHT
        bar_y    = row_y + 2
        bar_fill = int(bar_max_w * conf)

        # Colour logic
        is_correct  = (true_label is not None and
                       label.lower() == true_label.lower())
        bar_colour  = COLOUR_GREEN_GT if is_correct else (
                      COLOUR_GOLD if rank == 0 else COLOUR_SECONDARY)
        text_colour = COLOUR_GREEN_GT if is_correct else COLOUR_TEXT

        # Background bar
        cv2.rectangle(frame,
                      (panel_x1 + 10, bar_y),
                      (panel_x1 + 10 + bar_max_w, bar_y + 18),
                      (45, 45, 45), -1)
        # Filled confidence bar
        if bar_fill > 0:
            cv2.rectangle(frame,
                          (panel_x1 + 10, bar_y),
                          (panel_x1 + 10 + bar_fill, bar_y + 18),
                          bar_colour, -1)

        # Label text  (rank · word · confidence)
        prefix   = "★" if is_correct else f"#{rank + 1}"
        disp_lbl = label.upper()[:18]     # truncate long labels
        text_str = f"{prefix}  {disp_lbl:<20} {conf * 100:5.1f}%"
        cv2.putText(frame, text_str,
                    (panel_x1 + 10, bar_y + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, text_colour, 1,
                    cv2.LINE_AA)

    # ── Ground-truth footer ───────────────────────────────────────────────────
    if true_label is not None:
        top1_correct = (top_preds[0][0].lower() == true_label.lower())
        gt_colour    = COLOUR_GREEN_GT if top1_correct else (180, 80, 80)
        gt_text      = f"GT: {true_label.upper()}"
        cv2.putText(frame, gt_text,
                    (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, gt_colour, 2,
                    cv2.LINE_AA)

    return frame


def draw_video_info(frame:    np.ndarray,
                    filename: str,
                    n_frames: int,
                    cur_f:    int) -> np.ndarray:
    """Draw video name and progress in the top-left corner."""
    info = f"{filename}  [{cur_f + 1}/{n_frames}]"
    cv2.putText(frame, info, (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
                cv2.LINE_AA)
    # Play/pause hint
    cv2.putText(frame, "SPACE = pause   Q = next video",
                (10, frame.shape[0] - 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130, 130, 130), 1,
                cv2.LINE_AA)
    return frame


# ═══════════════════════════════════════════════════════════════════════════════
#  INFERENCE CORE
# ═══════════════════════════════════════════════════════════════════════════════

def run_inference(model,
                  tensor:    np.ndarray,
                  label_map: np.ndarray,
                  top_k:     int) -> list[tuple[str, float]]:
    """
    Run a single forward pass and return Top-K (label, confidence) pairs.

    Parameters
    ----------
    model     : tf.keras.Model
    tensor    : np.ndarray, shape (60, 159)
    label_map : np.ndarray of str
    top_k     : int

    Returns
    -------
    list of (label_str, conf_float) sorted by confidence descending
    """
    inp   = tensor[np.newaxis, ...]                          # (1, 60, 159)
    probs = model.predict(inp, verbose=0)[0]                 # (num_classes,)
    top_k = min(top_k, len(probs))
    top_i = np.argsort(probs)[::-1][:top_k]
    return [(str(label_map[i]), float(probs[i])) for i in top_i]


# ═══════════════════════════════════════════════════════════════════════════════
#  TERMINAL REPORT
# ═══════════════════════════════════════════════════════════════════════════════

def print_video_report(filename:   str,
                       top_preds:  list[tuple[str, float]],
                       true_label: Optional[str],
                       n_raw_f:    int,
                       top_k:      int) -> None:
    """Print a formatted terminal prediction table for one video."""
    print(f"\n  ┌──────────────────────────────────────────────────────")
    print(f"  │  File        : {filename}")
    print(f"  │  Raw frames  : {n_raw_f}  →  warped to 60 frames")
    if true_label:
        print(f"  │  Ground truth: {true_label.upper()}")
    print(f"  ├──────────────────────────────────────────────────────")
    print(f"  │  Rank  Label                       Confidence")
    print(f"  ├──────────────────────────────────────────────────────")
    for rank, (lbl, conf) in enumerate(top_preds):
        correct = (true_label is not None and lbl.lower() == true_label.lower())
        marker  = " ✓" if correct else "  "
        print(f"  │{marker} #{rank + 1}   {lbl:<30}  {conf * 100:6.2f}%")
    print(f"  └──────────────────────────────────────────────────────")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLAYBACK LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def playback_with_overlay(bgr_frames:  list[np.ndarray],
                          top_preds:   list[tuple[str, float]],
                          true_label:  Optional[str],
                          video_name:  str,
                          fps:         int = 25) -> None:
    """
    Replay the raw BGR frames in an OpenCV window with the prediction
    overlay rendered on each frame.

    Controls: SPACE = pause/resume,  Q = skip to next video
    """
    if not bgr_frames:
        return

    win_name = f"ISL Inference  —  {video_name}"
    n        = len(bgr_frames)
    paused   = False
    idx      = 0
    delay_ms = max(1, 1000 // fps)

    while True:
        frame      = bgr_frames[idx].copy()
        annotated  = draw_prediction_panel(frame, top_preds, true_label, video_name)
        annotated  = draw_video_info(annotated, video_name, n, idx)
        cv2.imshow(win_name, annotated)

        key = cv2.waitKey(delay_ms) & 0xFF

        if key == ord("q") or key == 27:          # Q or ESC → next video
            break
        elif key == ord(" "):                      # SPACE → toggle pause
            paused = not paused

        if not paused:
            idx = (idx + 1) % n                   # loop the clip

    cv2.destroyWindow(win_name)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FPS-agnostic ISL inference on unseen signer videos."
    )
    p.add_argument("--model",      default=DEFAULT_MODEL_PATH,
                   help="Path to trained .h5 model file.")
    p.add_argument("--label_map",  default=DEFAULT_LABEL_MAP,
                   help="Path to label_map.npy saved by data_pipeline.py.")
    p.add_argument("--input_dir",  default=DEFAULT_INPUT_DIR,
                   help="Directory containing test video files.")
    p.add_argument("--top_k",      type=int, default=DEFAULT_TOP_K,
                   help="Number of top predictions to display.")
    p.add_argument("--display",    action="store_true",
                   help="Enable the OpenCV playback window (disabled by default).")
    p.add_argument("--fps",        type=int, default=25,
                   help="Playback FPS for the overlay window (only with --display).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 70)
    print("  ISL INFERENCE  —  FPS-Agnostic  |  Unseen Signer")
    print("=" * 70)

    # ── Load model ────────────────────────────────────────────────────────────
    if not os.path.exists(args.model):
        sys.exit(f"[ERROR] Model not found: '{args.model}'\n"
                 "        Run train_tcn_unseen_signers.py first.")

    print(f"\n[INFO] Loading model: {args.model} …", end=" ", flush=True)
    model = tf.keras.models.load_model(args.model)
    print("done")
    print(f"[INFO] Input shape  : {model.input_shape}")
    print(f"[INFO] Output shape : {model.output_shape}")

    # ── Load label map ────────────────────────────────────────────────────────
    if not os.path.exists(args.label_map):
        sys.exit(f"[ERROR] Label map not found: '{args.label_map}'\n"
                 "        Ensure data_pipeline.py has been run.")

    label_map = np.load(args.label_map, allow_pickle=True)
    print(f"[INFO] Label map loaded: {len(label_map)} classes.")

    # ── Collect test videos ───────────────────────────────────────────────────
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        sys.exit(f"[ERROR] Input directory not found: '{args.input_dir}'")

    video_files = sorted([
        p for p in input_dir.iterdir()
        if p.suffix.lower() in DEFAULT_VIDEO_EXT
    ])
    if not video_files:
        sys.exit(f"[ERROR] No .mp4/.mov files found in '{args.input_dir}'")

    print(f"[INFO] Found {len(video_files)} test video(s) in '{args.input_dir}'")

    # ── Inference loop ────────────────────────────────────────────────────────
    mp_holistic = mp.solutions.holistic
    summary_rows: list[dict] = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=MP_MODEL_COMPLEXITY,
        smooth_landmarks=True,
        min_detection_confidence=MP_MIN_DETECT_CONFIDENCE,
        min_tracking_confidence=MP_MIN_TRACK_CONFIDENCE,
    ) as holistic:

        for vp in video_files:
            stem       = vp.stem
            true_label = parse_true_label(stem, label_map)

            print(f"\n[VIDEO] {vp.name}")
            print(f"        GT label : {true_label or '(unknown)'}")

            # ── Step 1: Extract raw skeleton + warp to 60 frames ──────────────
            try:
                tensor, bgr_frames = video_to_tensor(str(vp), holistic,
                                                     DEFAULT_TARGET_FRAMES)
            except IOError as exc:
                print(f"  [WARN] {exc}  — skipping.")
                continue

            n_raw = len(bgr_frames)
            print(f"        Raw frames: {n_raw}  \u2192  warped to {DEFAULT_TARGET_FRAMES}")

            # ── Step 2: Predict ───────────────────────────────────────────────
            top_preds = run_inference(model, tensor, label_map, args.top_k)

            # ── Step 3: Terminal report ───────────────────────────────────────
            print_video_report(vp.name, top_preds, true_label, n_raw, args.top_k)

            # ── Step 4: Collect summary data ──────────────────────────────────
            top1_label = top_preds[0][0]
            top1_conf  = top_preds[0][1]
            # Strip numeric prefix from label_map entries (e.g. "2. Cat" -> "cat")
            # so that GT labels like "cat" (from filename) match correctly.
            def _norm(s: str) -> str:
                import re
                s = re.sub(r'^\d+\.\s*', '', s).strip().lower()
                return s
            top1_ok = (true_label is not None and
                       _norm(top1_label) == _norm(true_label))
            top5_ok = (true_label is not None and
                       any(_norm(lbl) == _norm(true_label)
                           for lbl, _ in top_preds))
            summary_rows.append({
                "filename":   vp.name,
                "true_label": true_label or "",
                "pred_label": top1_label,
                "confidence": top1_conf,
                "top1_ok":    top1_ok,
                "top5_ok":    top5_ok,
            })

            # ── Step 5: Playback overlay window (only if --display passed) ────
            if args.display and bgr_frames:
                playback_with_overlay(bgr_frames, top_preds, true_label,
                                      vp.name, fps=args.fps)

    # ── Final summary table ───────────────────────────────────────────────────
    if summary_rows:
        print("\n" + "=" * 70)
        print("  INFERENCE SUMMARY")
        print("=" * 70)
        print(f"  {'File':<28}  {'GT':<18}  {'Pred':<18}  {'Conf':>6}  {'T1':>3}  {'T5':>3}")
        print("  " + "─" * 68)

        n_known   = sum(1 for r in summary_rows if r["true_label"])
        n_top1_ok = sum(1 for r in summary_rows if r["top1_ok"])
        n_top5_ok = sum(1 for r in summary_rows if r["top5_ok"])

        for r in summary_rows:
            t1_sym = "✓" if r["top1_ok"] else ("✗" if r["true_label"] else "?")
            t5_sym = "✓" if r["top5_ok"] else ("✗" if r["true_label"] else "?")
            print(f"  {r['filename']:<28}  "
                  f"{(r['true_label'] or '?').upper():<18}  "
                  f"{r['pred_label'].upper():<18}  "
                  f"{r['confidence'] * 100:5.1f}%  "
                  f"{t1_sym:>3}  {t5_sym:>3}")

        print("  " + "─" * 68)
        if n_known > 0:
            print(f"\n  Videos with known GT label : {n_known}/{len(summary_rows)}")
            print(f"  Top-1 accuracy             : "
                  f"{n_top1_ok}/{n_known}  ({n_top1_ok / n_known * 100:.1f}%)")
            print(f"  Top-5 accuracy             : "
                  f"{n_top5_ok}/{n_known}  ({n_top5_ok / n_known * 100:.1f}%)")

    print("\n[INFO] Inference complete.")


if __name__ == "__main__":
    main()
