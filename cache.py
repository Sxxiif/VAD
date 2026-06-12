"""
cache.py — Feature cache for VAD training.

Saves extracted features to disk so re-training only processes NEW files.
Cache is stored as: cache/features_<md5_of_filepath>.npy

How it works:
- Each file gets a cache key based on its path + file size + modified time
- If the key exists in cache → load instantly from disk
- If not → extract features, save to cache, use result
- Adding new files = only new files get processed
- Modifying an existing file = that file gets re-processed automatically
"""

import os
import json
import hashlib
import numpy as np


CACHE_DIR = "vad_cache"


def _file_key(filepath: str) -> str:
    """Generate a unique cache key from file path + size + modified time."""
    stat = os.stat(filepath)
    raw = f"{filepath}|{stat.st_size}|{stat.st_mtime}"
    return hashlib.md5(raw.encode()).hexdigest()


def get_cached(filepath: str):
    """Return cached features for a file, or None if not cached."""
    key = _file_key(filepath)
    cache_path = os.path.join(CACHE_DIR, f"{key}.npy")
    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:
            return None
    return None


def save_cache(filepath: str, features: np.ndarray):
    """Save extracted features to cache."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = _file_key(filepath)
    cache_path = os.path.join(CACHE_DIR, f"{key}.npy")
    try:
        np.save(cache_path, features)
    except Exception:
        pass


def cache_stats(noise_path: str, human_path: str) -> dict:
    """Return how many files are already cached vs need processing."""
    stats = {"cached": 0, "new": 0, "total": 0}
    for path in [noise_path, human_path]:
        if not os.path.exists(path):
            continue
        for f in os.listdir(path):
            if f.lower().endswith('.wav'):
                stats["total"] += 1
                fp = os.path.join(path, f)
                if get_cached(fp) is not None:
                    stats["cached"] += 1
                else:
                    stats["new"] += 1
    return stats


def clear_cache():
    """Delete all cached features (use when you want a full retrain)."""
    import shutil
    if os.path.exists(CACHE_DIR):
        shutil.rmtree(CACHE_DIR)
