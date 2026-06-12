"""
train.py — Train VAD model with data augmentation + confusion matrix report.
"""

import os
import sys
import numpy as np
import joblib
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from features import extract_features, augment_audio


def load_dataset(noise_path, human_path, log_cb, progress_cb, use_augmentation=True):
    X, y = [], []
    all_files = []

    for label_dir, label, path in [('noise', 0, noise_path), ('human', 1, human_path)]:
        if not os.path.exists(path):
            log_cb(f"  ⚠️  Folder not found: {path}\n")
            continue
        files = [(os.path.join(path, f), label)
                 for f in os.listdir(path) if f.lower().endswith('.wav')]
        log_cb(f"  Found {len(files)} files in '{label_dir}'\n")
        all_files.extend(files)

    total = len(all_files)
    if total == 0:
        return np.array([]), np.array([])

    aug_count = 0
    for i, (fp, label) in enumerate(all_files, 1):
        try:
            import librosa
            y_audio, sr = librosa.load(fp, sr=None, mono=True)

            # Original sample
            X.append(extract_features(y=y_audio, sr=sr))
            y.append(label)

            # Augmented samples (only for human to help with noisy speech)
            if use_augmentation and label == 1:
                for y_aug, sr_aug in augment_audio(y_audio, sr):
                    try:
                        X.append(extract_features(y=y_aug, sr=sr_aug))
                        y.append(label)
                        aug_count += 1
                    except Exception:
                        pass

        except Exception as e:
            log_cb(f"  ✗ Skipped {os.path.basename(fp)}: {e}\n")

        progress_cb(i / total * 0.55)

    log_cb(f"  ✅ {len(all_files)} original + {aug_count} augmented = {len(X)} total samples\n")
    return np.array(X), np.array(y)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--noise", default="dataset/noise")
    p.add_argument("--human", default="dataset/human")
    p.add_argument("--no-aug", action="store_true")
    args = p.parse_args()

    def log(msg): print(msg, end="")
    def prog(v): pass

    log("Loading dataset...\n")
    X, y = load_dataset(args.noise, args.human, log, prog, not args.no_aug)

    if len(X) == 0:
        print("❌ No data found.")
        sys.exit(1)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=300, class_weight='balanced',
        max_features='sqrt', min_samples_leaf=2,
        random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(classification_report(y_test, preds, target_names=['noise', 'human']))

    joblib.dump({"model": model, "scaler": scaler}, "vad_model.pkl")
    print("✅ Saved vad_model.pkl")
