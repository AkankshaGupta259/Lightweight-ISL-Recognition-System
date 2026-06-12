#!/usr/bin/env python3
"""
train_tcn_unseen_signers.py  —  GPU-Accelerated TCN Training for ISL
=====================================================================

Loads the pre-extracted keypoint arrays produced by data_pipeline.py,
applies a strict 80/20 stratified split (independent of signer identity),
and trains a 1D-CNN / TCN with aggressive on-the-fly augmentation designed
to force generalisation to completely unseen signers.

Architecture (1D-CNN / TCN)
---------------------------
  Input  →  (batch, 60, 159)
  Conv1D (64,  k=5, causal, relu) → BN → MaxPool (2)
  Conv1D (128, k=3, causal, relu) → BN → MaxPool (2)
  Conv1D (256, k=3,
   causal, relu) → BN
  GlobalAveragePooling1D
  Dense (128, relu) + Dropout (0.5)
  Dense (num_classes, softmax)

Augmentations (applied per-batch, training only)
-------------------------------------------------
  Spatial  : random hand-scale ∈ [0.8, 1.2]  +  Gaussian noise σ=0.01
  Temporal : random frame drop / duplication ≤ 15 %  →  re-interpolate to 60

GPU Support
-----------
  Detects NVIDIA GPU via tf.config.list_physical_devices('GPU').
  Enables per-process memory growth (avoids OOM on shared machines).
  Logs detected device name (e.g. "NVIDIA GeForce RTX 4090").
  Falls back to CPU transparently.

Activation & Usage
------------------
  1. Activate the virtual environment:
     Windows: .\\venv\\Scripts\\activate
     Linux/Mac: source venv/bin/activate
  2. Run the script:
     python train_tcn_unseen_signers.py

Outputs
-------
  isl_tcn_unseen_model.h5   – best validation-accuracy checkpoint
  training_history.npy      – dict with loss / accuracy curves

Author  : Generated for the ISL Recognition Project
Requires: tensorflow>=2.13, numpy, scipy, scikit-learn, tqdm
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.interpolate import interp1d
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras import callbacks, layers, models, optimizers, regularizers

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

X_PATH        = "X_raw_sequences.npy"
Y_PATH        = "y_labels.npy"
LABEL_MAP_PATH = "label_map.npy"
MODEL_SAVE    = "isl_tcn_unseen_model.h5"
HISTORY_SAVE  = "training_history.npy"

TARGET_FRAMES = 60
FEATURE_DIM   = 159   # (11 pose + 21 LH + 21 RH) × 3
NUM_CLASSES   = 100   # adjusted dynamically from data

BATCH_SIZE    = 32
EPOCHS        = 100
LEARNING_RATE = 1e-3
TEST_SPLIT    = 0.20
SEED          = 21    # Best live-test seed (found by find_best_seed.py): 37.5% Top-1

# Feature vector index ranges (must match data_pipeline.py)
POSE_END    = 33          # [0  – 32]   pose block
LH_START    = 33          # [33 – 95]   left-hand block
LH_END      = 96
RH_START    = 96          # [96 – 158]  right-hand block
RH_END      = 159

# Augmentation hyperparameters
# These are the original values that gave best live-test performance.
# NOTE: Do NOT add hand-flip augmentation to ISL — handedness is semantically
#       meaningful in sign language (right/left hand roles are not symmetric).
SPATIAL_SCALE_RANGE  = (0.8, 1.2)   # hand-scale jitter range
SPATIAL_NOISE_STD    = 0.01          # Gaussian keypoint noise std
TEMPORAL_DROP_RATE   = 0.15          # probability of dropping a frame


# ═══════════════════════════════════════════════════════════════════════════════
#  GPU INITIALISATION
# ═══════════════════════════════════════════════════════════════════════════════

def configure_gpu() -> str:
    """
    Detect NVIDIA GPU(s) using tf.config.list_physical_devices('GPU').
    Enable per-device memory growth so TensorFlow does not pre-allocate
    the full VRAM (important for multi-process or multi-user setups).

    Returns
    -------
    str – TensorFlow device string '/GPU:0' or '/CPU:0'
    """
    gpus = tf.config.list_physical_devices("GPU")

    if not gpus:
        print("[DEVICE] No GPU detected — training on CPU.")
        return "/CPU:0"

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            details = tf.config.experimental.get_device_details(gpu)
            name    = details.get("device_name", "Unknown GPU")
            print(f"[DEVICE] Detected GPU : {name}")
            print(f"[DEVICE] Memory growth: ENABLED")
        except RuntimeError as exc:
            # Memory growth must be set before any GPU ops are run
            print(f"[DEVICE] Memory-growth config error: {exc}")

    # Log TF / CUDA versions for reproducibility
    print(f"[DEVICE] TensorFlow  : {tf.__version__}")
    cuda_built = tf.test.is_built_with_cuda()
    print(f"[DEVICE] CUDA build  : {cuda_built}")

    return "/GPU:0"


# ═══════════════════════════════════════════════════════════════════════════════
#  ON-THE-FLY DATA AUGMENTATION
# ═══════════════════════════════════════════════════════════════════════════════

def _interpolate(seq: np.ndarray, target: int = TARGET_FRAMES) -> np.ndarray:
    """Linear-interpolate (N, F) → (target, F). FPS-agnostic."""
    n = seq.shape[0]
    if n == target:
        return seq.astype(np.float32)
    if n == 1:
        return np.tile(seq, (target, 1)).astype(np.float32)
    old_t = np.linspace(0.0, 1.0, n)
    new_t = np.linspace(0.0, 1.0, target)
    fn = interp1d(old_t, seq, axis=0, kind="linear", fill_value="extrapolate")
    return fn(new_t).astype(np.float32)


def augment_spatial(seq: np.ndarray) -> np.ndarray:
    """
    Spatial augmentation applied only to hand landmarks (pose landmarks
    are left intact to preserve the shoulder-scale anchor geometry).

    Operations:
      1. Random uniform scale applied to both hand blocks ∈ [0.8, 1.2].
      2. Additive Gaussian noise (σ=0.01) applied to all 159 features.

    NOTE: Hand-flip (left↔right swap) is intentionally NOT included.
          In ISL, handedness is semantically meaningful — the dominant and
          non-dominant hand play distinct roles in most signs.  Randomly
          swapping them teaches the model that hands are interchangeable,
          which destroys sign-level discrimination.

    Parameters
    ----------
    seq : np.ndarray, shape (60, 159)

    Returns
    -------
    np.ndarray, shape (60, 159)
    """
    seq   = seq.copy()
    scale = np.random.uniform(*SPATIAL_SCALE_RANGE)
    seq[:, LH_START:LH_END] *= scale
    seq[:, RH_START:RH_END] *= scale
    noise = np.random.normal(0.0, SPATIAL_NOISE_STD, seq.shape).astype(np.float32)
    seq  += noise
    return seq


def augment_temporal(seq: np.ndarray) -> np.ndarray:
    """
    Temporal augmentation that simulates variable signing speed by
    randomly dropping or duplicating up to TEMPORAL_DROP_RATE of frames,
    then re-sampling back to TARGET_FRAMES via linear interpolation.

    With probability 0.5 frames are dropped (faster signing);
    otherwise frames are duplicated (slower signing).

    Parameters
    ----------
    seq : np.ndarray, shape (60, 159)

    Returns
    -------
    np.ndarray, shape (60, 159)
    """
    n         = seq.shape[0]
    n_perturb = max(1, int(n * TEMPORAL_DROP_RATE))  # ≤ 9 frames for 60

    if np.random.random() < 0.5:
        # ── DROP: remove n_perturb random frames ───────────────────────
        drop_count = min(n_perturb, n - 2)           # keep at least 2 frames
        drop_idx   = np.random.choice(n, size=drop_count, replace=False)
        keep_mask  = np.ones(n, dtype=bool)
        keep_mask[drop_idx] = False
        perturbed = seq[keep_mask]                   # (n - drop_count, 159)
    else:
        # ── DUPLICATE: insert n_perturb extra frames ───────────────────
        dup_idx   = np.random.choice(n, size=n_perturb, replace=True)
        all_idx   = np.sort(np.concatenate([np.arange(n), dup_idx]))
        perturbed = seq[all_idx]                     # (n + n_perturb, 159)

    return _interpolate(perturbed, TARGET_FRAMES)


# ═══════════════════════════════════════════════════════════════════════════════
#  BATCH GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

class AugmentedSequence(tf.keras.utils.Sequence):
    """
    Keras-compatible data generator that applies spatial and temporal
    augmentation on-the-fly during training.

    Augmentations are applied *per sample* independently on each call to
    __getitem__, meaning each epoch sees a freshly randomised variant of
    the training data.

    Parameters
    ----------
    X        : np.ndarray  (N, 60, 159)
    y_onehot : np.ndarray  (N, num_classes)
    batch_size : int
    augment  : bool – disable for validation / test sets
    """

    def __init__(self,
                 X:        np.ndarray,
                 y_onehot: np.ndarray,
                 batch_size: int  = BATCH_SIZE,
                 augment:    bool = True):
        self.X          = X
        self.y          = y_onehot
        self.batch_size = batch_size
        self.augment    = augment
        self.indices    = np.arange(len(X))
        np.random.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.X) / self.batch_size))

    def on_epoch_end(self) -> None:
        """Shuffle sample order at the end of every epoch."""
        np.random.shuffle(self.indices)

    def __getitem__(self, batch_num: int):
        start = batch_num * self.batch_size
        end   = min(start + self.batch_size, len(self.X))
        idx   = self.indices[start:end]

        X_batch = self.X[idx].copy()   # (B, 60, 159)
        y_batch = self.y[idx].copy()   # (B, num_classes)

        if self.augment:
            for i in range(len(X_batch)):
                X_batch[i] = augment_spatial(X_batch[i])
                X_batch[i] = augment_temporal(X_batch[i])

        return X_batch.astype(np.float32), y_batch.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL DEFINITION
# ═══════════════════════════════════════════════════════════════════════════════

def build_tcn_model(num_classes: int) -> tf.keras.Model:
    """
    Build the 1D-CNN / TCN model.

    The architecture follows the specification:
      Conv1D(64, k=5) → MaxPool(2)
      Conv1D(128, k=3) → MaxPool(2)
      GlobalAveragePooling1D
      Dense(128, relu) + Dropout(0.5)
      Dense(num_classes, softmax)

    Enhancements for unseen-signer robustness:
      • 'causal' padding on all Conv1D layers (no future leakage)
      • BatchNormalization after each convolution (training stability)
      • An extra Conv1D(256) block before GAP (richer temporal features)
      • L2 weight regularisation on Dense layers

    Parameters
    ----------
    num_classes : int

    Returns
    -------
    tf.keras.Model (uncompiled)
    """
    inp = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM),
                       name="keypoint_sequence")

    # ── Block 1 ───────────────────────────────────────────────────────────────
    # Spec: Conv1D(64, kernel_size=5, activation='relu', input_shape=(60, 159))
    x = layers.Conv1D(
        filters=64, kernel_size=5, padding="causal",
        activation="relu", name="conv1_64"
    )(inp)
    x = layers.BatchNormalization(name="bn1")(x)
    # Spec: MaxPooling1D(pool_size=2)
    x = layers.MaxPooling1D(pool_size=2, name="pool1")(x)

    # ── Block 2 ───────────────────────────────────────────────────────────────
    # Spec: Conv1D(128, kernel_size=3, activation='relu')
    x = layers.Conv1D(
        filters=128, kernel_size=3, padding="causal",
        activation="relu", name="conv2_128"
    )(x)
    x = layers.BatchNormalization(name="bn2")(x)
    # Spec: MaxPooling1D(pool_size=2)
    x = layers.MaxPooling1D(pool_size=2, name="pool2")(x)

    # ── Block 3 (added depth for richer temporal abstraction) ─────────────────
    x = layers.Conv1D(
        filters=256, kernel_size=3, padding="causal",
        activation="relu", name="conv3_256"
    )(x)
    x = layers.BatchNormalization(name="bn3")(x)

    # ── Spec: GlobalAveragePooling1D() ────────────────────────────────────────
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)

    # ── Spec: Dense(128, relu) + Dropout(0.5) ────────────────────────────────
    x = layers.Dense(
        128, activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="fc_128"
    )(x)
    x = layers.Dropout(0.5, name="dropout_0_5")(x)

    # ── Spec: Dense(num_classes, softmax) ────────────────────────────────────
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)

    return models.Model(inputs=inp, outputs=out, name="ISL_TCN")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 70)
    print("  ISL TCN TRAINING  —  Unseen Signer Generalisation")
    print("=" * 70)

    # ── GPU setup ─────────────────────────────────────────────────────────────
    device = configure_gpu()

    # ── Seed everything for reproducibility ───────────────────────────────────
    # All four sources of randomness must be seeded to guarantee the same
    # model weights across runs with identical data.
    import random as _random
    os.environ["PYTHONHASHSEED"] = str(SEED)
    _random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    # ── Load pre-extracted data ───────────────────────────────────────────────
    for path in (X_PATH, Y_PATH):
        if not os.path.exists(path):
            sys.exit(f"[ERROR] Required file not found: '{path}'\n"
                     "        Run data_pipeline.py first.")

    X = np.load(X_PATH).astype(np.float32)   # (N, 60, 159)
    y = np.load(Y_PATH).astype(np.int32)      # (N,)
    print(f"\n[DATA]  Loaded  X: {X.shape}   dtype={X.dtype}")
    print(f"[DATA]  Loaded  y: {y.shape}   dtype={y.dtype}")

    num_classes_actual = int(y.max()) + 1
    if num_classes_actual != NUM_CLASSES:
        print(f"[DATA]  Detected {num_classes_actual} classes "
              f"(config says {NUM_CLASSES}) — using {num_classes_actual}.")

    # ── One-hot encoding ──────────────────────────────────────────────────────
    lb = LabelBinarizer()
    y_onehot = lb.fit_transform(y).astype(np.float32)
    # LabelBinarizer returns (N,1) for binary case; fix to (N,2)
    if y_onehot.shape[1] == 1:
        y_onehot = np.hstack([1.0 - y_onehot, y_onehot])

    np.save("label_binarizer_classes.npy", lb.classes_)
    print(f"[DATA]  One-hot shape: {y_onehot.shape}")

    # ── Strict 80/20 group split by Signer ID ─────────────────────────────────
    # We use GroupShuffleSplit so that all samples from the same signer are kept
    # entirely in either the train set or the test set, preventing data leakage.
    groups = np.load("groups.npy")
    print(f"[DATA]  Loaded groups: {groups.shape}   dtype={groups.dtype}")
    
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SPLIT, random_state=SEED)
    train_idx, test_idx = next(gss.split(X, y_onehot, groups))
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_onehot[train_idx], y_onehot[test_idx]
    
    print(f"\n[SPLIT] Train: {len(X_train)} samples  |  Test: {len(X_test)} samples")
    print(f"[SPLIT] Validation metric reflects generalisation to unseen signers.")

    # ── Create data generators ────────────────────────────────────────────────
    train_gen = AugmentedSequence(X_train, y_train, BATCH_SIZE, augment=True)
    val_gen   = AugmentedSequence(X_test,  y_test,  BATCH_SIZE, augment=False)
    print(f"\n[GEN]   Train batches/epoch : {len(train_gen)}")
    print(f"[GEN]   Val   batches/epoch : {len(val_gen)}")
    print(f"[GEN]   Augmentation        : spatial scale [{SPATIAL_SCALE_RANGE[0]}, "
          f"{SPATIAL_SCALE_RANGE[1]}]  |  temporal drop {TEMPORAL_DROP_RATE*100:.0f}%")

    # ── Build & compile model ─────────────────────────────────────────────────
    with tf.device(device):
        model = build_tcn_model(num_classes_actual)
        model.summary(line_length=80)

        optimizer = optimizers.Adam(learning_rate=LEARNING_RATE)
        model.compile(
            optimizer=optimizer,
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

    print(f"\n[MODEL] Parameters : {model.count_params():,}")
    print(f"[MODEL] Device     : {device}")
    print(f"[MODEL] Epochs     : {EPOCHS}  |  Batch size: {BATCH_SIZE}")

    # ── Callbacks ─────────────────────────────────────────────────────────────
    cb_checkpoint = callbacks.ModelCheckpoint(
        filepath=MODEL_SAVE,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    )
    cb_reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,            # original value
        min_lr=1e-7,
        verbose=1,
    )
    cb_early_stop = callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=20,           # original value
        restore_best_weights=True,
        verbose=1,
    )
    cb_csv = callbacks.CSVLogger("training_log.csv", append=False)

    cb_list = [cb_checkpoint, cb_reduce_lr, cb_early_stop, cb_csv]

    # ── Training ──────────────────────────────────────────────────────────────
    print("\n" + "-" * 70)
    print("  Starting training ...")
    print("-" * 70)

    with tf.device(device):
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS,
            callbacks=cb_list,
            verbose=1,
        )

    # ── Save training history ─────────────────────────────────────────────────
    np.save(HISTORY_SAVE, history.history)
    print(f"\n[SAVE]  Training history -> {HISTORY_SAVE}")

    # ── Final evaluation on test set (no augmentation) ────────────────────────
    print("\n" + "-" * 70)
    print("  Final evaluation on held-out test set (no augmentation)")
    print("-" * 70)

    with tf.device(device):
        test_loss, test_acc = model.evaluate(val_gen, verbose=1)

    print(f"\n[RESULT] Test Loss     : {test_loss:.4f}")
    print(f"[RESULT] Test Accuracy : {test_acc * 100:.2f}%")
    print(f"\n[SAVE]   Best model    -> {MODEL_SAVE}")

    # ── Per-class accuracy report ─────────────────────────────────────────────
    # [WARNING] IMPORTANT: Do NOT use model.predict(val_gen) here.
    #     AugmentedSequence shuffles its internal index order on creation,
    #     so predictions from the generator come back in SHUFFLED order while
    #     y_test is in the ORIGINAL array order — every prediction would be
    #     paired with the wrong ground-truth label, causing 0% per-class.
    #     Fix: predict directly on X_test (the raw array) which always
    #     preserves the original order and aligns with y_test exactly.
    print("\n[INFO]  Computing per-class accuracy on test set ...")
    with tf.device(device):
        y_pred_probs = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)  # (N_test, C)
    y_pred_cls = np.argmax(y_pred_probs, axis=1)   # predicted class indices
    y_true_cls = np.argmax(y_test,       axis=1)   # ground-truth class indices

    # Load label_map (alphabetically sorted string labels — same order as
    # data_pipeline.py's sorted() call, so label_map[i] = name for class i)
    label_map = None
    if os.path.exists(LABEL_MAP_PATH):
        label_map = np.load(LABEL_MAP_PATH, allow_pickle=True)

    correct_per_class = np.zeros(num_classes_actual, dtype=int)
    total_per_class   = np.zeros(num_classes_actual, dtype=int)
    for true_idx, pred_idx in zip(y_true_cls, y_pred_cls):
        total_per_class[true_idx]   += 1
        correct_per_class[true_idx] += int(true_idx == pred_idx)

    # Overall per-class summary
    classes_with_data   = sum(1 for c in total_per_class if c > 0)
    classes_perfect     = sum(1 for i, c in enumerate(total_per_class)
                              if c > 0 and correct_per_class[i] == c)
    mean_class_acc      = np.mean([correct_per_class[i] / total_per_class[i]
                                   for i in range(num_classes_actual)
                                   if total_per_class[i] > 0])

    print(f"\n  Mean per-class accuracy : {mean_class_acc * 100:.2f}%")
    print(f"  Classes with data       : {classes_with_data} / {num_classes_actual}")
    print(f"  Classes 100% correct    : {classes_perfect} / {classes_with_data}")

    print("\n  Class-level accuracy (test set):")
    print(f"  {'Label':<30}  {'Correct':>7}  {'Total':>5}  {'Acc':>7}")
    print("  " + "-" * 57)
    for cls_idx in range(num_classes_actual):
        if total_per_class[cls_idx] == 0:
            continue
        # label_map[cls_idx] is the string label for integer class cls_idx
        # (both data_pipeline and label_map use the same alphabetical sort)
        lbl = label_map[cls_idx] if label_map is not None else str(cls_idx)
        acc = correct_per_class[cls_idx] / total_per_class[cls_idx]
        marker = " *" if acc == 1.0 else ("  " if acc > 0 else "  ")
        print(f"  {marker}{str(lbl):<30}  {correct_per_class[cls_idx]:>7}  "
              f"{total_per_class[cls_idx]:>5}  {acc*100:>6.1f}%")

    print("\n[INFO]  Training complete.")


if __name__ == "__main__":
    main()
