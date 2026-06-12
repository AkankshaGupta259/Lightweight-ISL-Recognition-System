import os
import cv2
import numpy as np
from pathlib import Path

def discover_dataset(root: str) -> list[tuple[str, str]]:
    pairs = []
    root_path = Path(root).resolve()
    class_dirs = sorted([d for d in root_path.iterdir() if d.is_dir()])
    for cls_dir in class_dirs:
        label = cls_dir.name
        for ext in {".mp4", ".mov"}:
            for vp in sorted(cls_dir.rglob(f"*{ext}")):
                pairs.append((str(vp), label))
    return pairs

pairs = discover_dataset("D:/Akanksha/ISL-Recognition-System/Datasets/Include-copy")
groups = []

for vp, _ in pairs:
    cap = cv2.VideoCapture(vp)
    if not cap.isOpened():
        continue
    ret, _ = cap.read()
    cap.release()
    if ret:
        groups.append(Path(vp).stem)

print(f"Found {len(groups)} valid videos. Target is 1454.")
if len(groups) == 1454:
    np.save("groups.npy", np.array(groups))
    print("groups.npy generated successfully.")
else:
    print("Count mismatch!")
