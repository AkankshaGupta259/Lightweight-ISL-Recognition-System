#!/usr/bin/env python3
"""
data_pipeline.py  —  ISL Keypoint Extraction & Normalisation Pipeline
======================================================================

Recursively discovers every .mp4 and .mov video under DATASET_DIR, which must
follow the structure:

    dataset/
        word_label_1/
            signer1.mp4
            signer2.mov
            ...
        word_label_2/
            ...

For each video the script:
  1. Decodes every frame with OpenCV (FPS-agnostic).
  2. Runs MediaPipe Holistic to extract skeleton keypoints.
  3. Assembles a 159-element feature vector per frame:
       [0  – 32]  11 upper-body pose landmarks × (x, y, z)
       [33 – 95]  21 left-hand  landmarks × (x, y, z)
       [96 – 158] 21 right-hand landmarks × (x, y, z)
  4. Applies scale-invariant normalisation per frame:
       • Centres all coordinates on the mid-shoulder anchor.
       • Divides all coordinates by the Euclidean shoulder width.
  5. Linearly interpolates the variable-length sequence to exactly 60 frames.

Activation & Usage
------------------
  1. Activate the virtual environment:
     Windows: .\\venv\\Scripts\\activate
     Linux/Mac: source venv/bin/activate
  2. Run the script:
     python data_pipeline.py

Outputs
-------
  X_raw_sequences.npy   —  float32  (N, 60, 159)
  y_labels.npy          —  int32    (N,)
  label_map.npy         —  str      (num_classes,)  index → word

Author  : Generated for the ISL Recognition Project
Requires: mediapipe, opencv-python, numpy, scipy, tqdm
"""

import os
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from scipy.interpolate import interp1d
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

DATASET_DIR   = "./Datasets/Include-copy"           # root; immediate sub-folders = class labels
OUTPUT_X      = "X_raw_sequences.npy"
OUTPUT_Y      = "y_labels.npy"
LABEL_MAP_OUT = "label_map.npy"
TARGET_FRAMES = 60
VIDEO_EXT     = {".mp4", ".mov"}

# ── MediaPipe Holistic settings ────────────────────────────────────────────────
MP_MODEL_COMPLEXITY        = 1     # 0=lite, 1=full, 2=heavy
MP_MIN_DETECT_CONFIDENCE   = 0.5
MP_MIN_TRACKING_CONFIDENCE = 0.5
MP_SMOOTH_LANDMARKS        = True

# ── Upper-body pose landmark indices (from MediaPipe's 33-point set) ──────────
#
#   0  – nose            7  – left ear          8  – right ear
#  11  – left shoulder  12  – right shoulder
#  13  – left elbow     14  – right elbow
#  15  – left wrist     16  – right wrist
#  23  – left hip       24  – right hip
#
POSE_INDICES: list[int] = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]

# Local (post-filtering) indices within the 11-point pose block
POSE_NOSE_LOCAL           = POSE_INDICES.index(0)   # → 0
POSE_LEFT_SHOULDER_LOCAL  = POSE_INDICES.index(11)  # → 3
POSE_RIGHT_SHOULDER_LOCAL = POSE_INDICES.index(12)  # → 4

NUM_POSE    = len(POSE_INDICES)  # 11
NUM_HAND    = 21
FEATURE_DIM = (NUM_POSE + NUM_HAND * 2) * 3  # 159


# ═══════════════════════════════════════════════════════════════════════════════
#  KEYPOINT EXTRACTION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _pose_xyz(landmark_list, global_idx: int) -> np.ndarray:
    """Return (x, y, z) for a pose landmark; zeros when not detected."""
    if landmark_list is None:
        return np.zeros(3, dtype=np.float32)
    lm = landmark_list.landmark[global_idx]
    return np.array([lm.x, lm.y, lm.z], dtype=np.float32)


def _hand_xyz(landmark_list) -> np.ndarray:
    """Return flattened (63,) array for a hand; zeros when not detected."""
    if landmark_list is None:
        return np.zeros(NUM_HAND * 3, dtype=np.float32)
    coords = []
    for lm in landmark_list.landmark:
        coords += [lm.x, lm.y, lm.z]
    return np.array(coords, dtype=np.float32)


def extract_frame_features(results) -> np.ndarray:
    """
    Build the 159-dimensional feature vector from a MediaPipe Holistic result.

    Layout:
        pose_block  (33 values) – 11 filtered pose landmarks × 3
        lh_block    (63 values) – 21 left-hand  landmarks × 3
        rh_block    (63 values) – 21 right-hand landmarks × 3
    """
    pose_block = np.zeros(NUM_POSE * 3, dtype=np.float32)
    if results.pose_landmarks is not None:
        for local_i, global_i in enumerate(POSE_INDICES):
            pose_block[local_i * 3: local_i * 3 + 3] = _pose_xyz(
                results.pose_landmarks, global_i
            )

    lh_block = _hand_xyz(results.left_hand_landmarks)
    rh_block = _hand_xyz(results.right_hand_landmarks)

    return np.concatenate([pose_block, lh_block, rh_block])  # (159,)


# ═══════════════════════════════════════════════════════════════════════════════
#  SCALE-INVARIANT NORMALISATION
# ═══════════════════════════════════════════════════════════════════════════════

def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """
    Apply two-step scale-invariant spatial normalisation to a single frame
    so that predictions are robust to camera distance and signer body size.

    Step 1 – Centering
        Compute the mid-shoulder anchor as the average of left-shoulder
        and right-shoulder (x, y, z).  Subtract the anchor from every
        keypoint in the frame.

    Step 2 – Scaling
        Compute the Euclidean distance between the (centred) left and
        right shoulder points.  Divide every coordinate by this value.

    If no pose is detected (shoulders are zero-padded), centering is
    applied but scaling is skipped to avoid divide-by-zero.

    Parameters
    ----------
    frame : np.ndarray, shape (159,)

    Returns
    -------
    np.ndarray, shape (159,)  — normalised frame
    """
    frame = frame.copy()

    ls_start = POSE_LEFT_SHOULDER_LOCAL  * 3   # byte offset 9
    rs_start = POSE_RIGHT_SHOULDER_LOCAL * 3   # byte offset 12

    left_shoulder  = frame[ls_start : ls_start + 3]
    right_shoulder = frame[rs_start : rs_start + 3]

    # Mid-shoulder anchor
    anchor = (left_shoulder + right_shoulder) * 0.5

    # Shoulder width (scale reference)
    shoulder_dist = float(np.linalg.norm(right_shoulder - left_shoulder))

    # Reshape to (53, 3) for vectorised subtract/divide
    coords = frame.reshape(-1, 3)
    coords = coords - anchor  # centering

    if shoulder_dist > 1e-6:
        coords = coords / shoulder_dist  # scaling

    return coords.flatten().astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
#  TEMPORAL INTERPOLATION
# ═══════════════════════════════════════════════════════════════════════════════

def interpolate_sequence(seq: np.ndarray,
                         target: int = TARGET_FRAMES) -> np.ndarray:
    """
    Re-sample an (N, 159) keypoint sequence to (target, 159) frames using
    linear interpolation along the time axis.

    Timestamps are normalised to [0, 1] so the operation is FPS-agnostic.

    Edge cases
    ----------
    - N == 0        → return all-zeros tensor of shape (target, 159)
    - N == 1        → tile the single frame to fill target frames
    - N == target   → return as-is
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
    fn = interp1d(old_t, seq, axis=0, kind="linear", fill_value="extrapolate")
    return fn(new_t).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
#  VIDEO PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def process_video(video_path: str, holistic) -> np.ndarray | None:
    """
    Decode a video file frame-by-frame, extract skeleton features,
    apply per-frame normalisation, then interpolate to TARGET_FRAMES.

    Parameters
    ----------
    video_path : str   – full path to .mp4 or .mov file
    holistic   : mp.solutions.holistic.Holistic – shared MediaPipe context

    Returns
    -------
    np.ndarray  shape (TARGET_FRAMES, FEATURE_DIM) or None on failure
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [WARN] Cannot open video: {video_path}", file=sys.stderr)
        return None

    frame_list: list[np.ndarray] = []

    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        rgb     = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)
        feat    = extract_frame_features(results)
        feat    = normalize_frame(feat)
        frame_list.append(feat)

    cap.release()

    if len(frame_list) == 0:
        print(f"  [WARN] Zero frames decoded: {video_path}", file=sys.stderr)
        return None

    raw_seq = np.stack(frame_list, axis=0)          # (N, 159)
    return interpolate_sequence(raw_seq, TARGET_FRAMES)  # (60, 159)


# ═══════════════════════════════════════════════════════════════════════════════
#  DATASET DISCOVERY
# ═══════════════════════════════════════════════════════════════════════════════

def discover_dataset(root: str) -> list[tuple[str, str]]:
    """
    Walk `root` and return a list of (video_path, label) pairs.

    The label is the name of the *immediate parent folder* of each video file,
    which corresponds to the signed word.  Sub-directories are searched
    recursively so any depth of organisation under a class folder is supported.

    Parameters
    ----------
    root : str – path to the dataset root directory

    Returns
    -------
    list of (str, str) – sorted by label then file path
    """
    pairs: list[tuple[str, str]] = []
    root_path = Path(root).resolve()

    if not root_path.is_dir():
        sys.exit(f"[ERROR] Dataset directory not found: '{root}'")

    class_dirs = sorted([d for d in root_path.iterdir() if d.is_dir()])
    if not class_dirs:
        sys.exit(f"[ERROR] No sub-directories (class labels) found in '{root}'")

    for cls_dir in class_dirs:
        label = cls_dir.name
        for ext in VIDEO_EXT:
            for vp in sorted(cls_dir.rglob(f"*{ext}")):
                pairs.append((str(vp), label))

    return pairs


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 70)
    print("  ISL DATA PIPELINE  —  Keypoint Extraction & Normalisation")
    print("=" * 70)

    # ── 1. Discover all videos ────────────────────────────────────────────────
    video_pairs = discover_dataset(DATASET_DIR)
    if not video_pairs:
        sys.exit("[ERROR] No .mp4 or .mov files found. Check DATASET_DIR.")

    labels_sorted = sorted({lbl for _, lbl in video_pairs})
    label_to_idx  = {lbl: i for i, lbl in enumerate(labels_sorted)}

    print(f"\n[INFO] Dataset root  : {Path(DATASET_DIR).resolve()}")
    print(f"[INFO] Total videos  : {len(video_pairs)}")
    print(f"[INFO] Unique classes: {len(labels_sorted)}")
    print(f"[INFO] Feature dim   : {FEATURE_DIM}  ({NUM_POSE} pose + "
          f"{NUM_HAND} LH + {NUM_HAND} RH keypoints × 3)")
    print(f"[INFO] Target frames : {TARGET_FRAMES}")

    # Save label map so downstream scripts can decode integer labels
    np.save(LABEL_MAP_OUT, np.array(labels_sorted, dtype=object))
    print(f"[INFO] Label map saved → {LABEL_MAP_OUT}")

    # ── 2. Extract keypoints with MediaPipe Holistic ──────────────────────────
    mp_holistic = mp.solutions.holistic
    X_list: list[np.ndarray] = []
    y_list: list[int]        = []
    skipped                  = 0

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=MP_MODEL_COMPLEXITY,
        smooth_landmarks=MP_SMOOTH_LANDMARKS,
        min_detection_confidence=MP_MIN_DETECT_CONFIDENCE,
        min_tracking_confidence=MP_MIN_TRACKING_CONFIDENCE,
    ) as holistic:

        for video_path, label in tqdm(video_pairs,
                                       desc="Extracting",
                                       unit="video",
                                       ncols=80):
            seq = process_video(video_path, holistic)
            if seq is None:
                skipped += 1
                continue

            X_list.append(seq)
            y_list.append(label_to_idx[label])

    if not X_list:
        sys.exit("[ERROR] No valid sequences extracted. "
                 "Verify videos are readable and MediaPipe can detect pose.")

    # ── 3. Assemble and save arrays ───────────────────────────────────────────
    X = np.stack(X_list, axis=0).astype(np.float32)  # (N, 60, 159)
    y = np.array(y_list, dtype=np.int32)              # (N,)

    print(f"\n[INFO] Extraction complete.")
    print(f"       Processed : {len(X_list)} sequences")
    print(f"       Skipped   : {skipped} videos")
    print(f"       X shape   : {X.shape}   dtype={X.dtype}")
    print(f"       y shape   : {y.shape}   dtype={y.dtype}")

    # Sanity check: report any class with zero samples
    counts = np.bincount(y, minlength=len(labels_sorted))
    zero_classes = [labels_sorted[i] for i, c in enumerate(counts) if c == 0]
    if zero_classes:
        print(f"\n[WARN] Classes with 0 samples: {zero_classes}")

    print(f"\n[INFO] Saving {OUTPUT_X}  …", end=" ", flush=True)
    np.save(OUTPUT_X, X)
    print("done")

    print(f"[INFO] Saving {OUTPUT_Y}  …", end=" ", flush=True)
    np.save(OUTPUT_Y, y)
    print("done")

    print("\n[INFO] Pipeline finished successfully.")
    print(f"       Per-class sample distribution (min/mean/max): "
          f"{counts.min()} / {counts.mean():.1f} / {counts.max()}")


if __name__ == "__main__":
    main()
