"""
features.py — VAD feature extraction, speed-optimised.
Fast, reliable features that work well for voice-in-noise detection
including FM/AM/PSK/FSK/QUAM recordings.

Removed slow operations:
- librosa.piptrack (pitch estimation) — 5-10s per file
- librosa.feature.tonnetz — slow harmonic analysis
- amplitude periodicity autocorrelation — O(n^2)
- librosa.effects.harmonic() — expensive source separation

Kept fast, high-value features:
- MFCC mean + std (26) — core speech descriptor
- Delta MFCC (13) — speech dynamics
- Spectral features (6) — centroid, rolloff, bandwidth, flux, ZCR, RMS
- Mel band energies (8) — coarse frequency distribution
- Chroma (12) — pitch class (fast via STFT)
- Voice band ratio (1) — energy in 300-3400Hz vs total
- Spectral flatness (1) — noise vs tonal signal
- Carrier concentration (1) — detects pure carrier vs spread voice
- Amplitude variance ratio (1) — AM/voice envelope pattern

Total: 69 features — fast and RF-aware
"""

import numpy as np
import librosa
from concurrent.futures import ProcessPoolExecutor, as_completed

FEATURE_COUNT = 69


def extract_features(file_path: str = None, y: np.ndarray = None,
                     sr: int = None, n_mfcc: int = 13) -> np.ndarray:
    if file_path is not None:
        y, sr = librosa.load(file_path, sr=None, mono=True)

    if y is None or sr is None:
        raise ValueError("Provide either file_path or both y and sr.")

    # ── MFCC mean + std ──
    mfcc      = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc.T, axis=0)
    mfcc_std  = np.std(mfcc.T, axis=0)

    # ── Delta MFCC — safe width for short files ──
    delta_width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1
                      else mfcc.shape[1] - 1)
    delta_width = max(delta_width, 3)
    delta_mean  = np.mean(librosa.feature.delta(mfcc, width=delta_width).T, axis=0)

    # ── Spectral features (all fast) ──
    spec_centroid  = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spec_rolloff   = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    spec_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    zcr            = np.mean(librosa.feature.zero_crossing_rate(y))
    rms            = np.mean(librosa.feature.rms(y=y))

    # Spectral flux — voice changes spectrum rapidly, carrier is flat
    stft       = np.abs(librosa.stft(y))
    spec_flux  = float(np.mean(np.diff(stft, axis=1) ** 2))

    # ── Mel band energies (8 bands, fast) ──
    mel          = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=8)
    mel_energies = np.mean(mel, axis=1)

    # ── Chroma (fast via STFT) ──
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)

    # ── Voice band ratio — 300-3400 Hz (human speech band) ──
    fft_mag      = np.abs(np.fft.rfft(y))
    freqs        = np.fft.rfftfreq(len(y), d=1.0 / sr)
    voice_mask   = (freqs >= 300) & (freqs <= 3400)
    total_energy = np.sum(fft_mag ** 2) + 1e-9
    voice_ratio  = float(np.sum(fft_mag[voice_mask] ** 2) / total_energy)

    # ── Spectral flatness — noisy=flat, voice=peaked ──
    spec_flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))

    # ── Carrier concentration — pure carrier peaks at one freq ──
    fft_norm             = fft_mag / (np.sum(fft_mag) + 1e-9)
    carrier_concentration = float(np.max(fft_norm))

    # ── Amplitude envelope variance ratio (fast version) ──
    # Uses RMS frames instead of full harmonic separation
    rms_frames = librosa.feature.rms(y=y)[0]
    amp_mean   = np.mean(rms_frames) + 1e-9
    amp_var    = float(np.var(rms_frames) / amp_mean)

    return np.hstack([
        mfcc_mean,            # 13
        mfcc_std,             # 13
        delta_mean,           # 13
        spec_centroid,        # 1
        spec_rolloff,         # 1
        spec_bandwidth,       # 1
        spec_flux,            # 1
        zcr,                  # 1
        rms,                  # 1
        mel_energies,         # 8
        chroma,               # 12
        voice_ratio,          # 1
        spec_flatness,        # 1
        carrier_concentration,# 1
        amp_var,              # 1
    ])  # Total: 69 features


def augment_audio(y: np.ndarray, sr: int):
    """
    2 fast augmentations for RF-modulated voice.
    No pitch shift (slow). Just noise and time stretch.
    """
    augmented = []

    # 1. Add receiver noise
    noise_amp = 0.02 * np.random.uniform(0.5, 1.5) * np.max(np.abs(y) + 1e-9)
    augmented.append((y + noise_amp * np.random.normal(size=y.shape), sr))

    # 2. Time stretch
    try:
        rate = np.random.choice([0.92, 1.08])
        augmented.append((librosa.effects.time_stretch(y, rate=rate), sr))
    except Exception:
        pass

    return augmented


def _process_file(args):
    """Parallel worker with two-level cache."""
    fp, label, use_aug = args
    results = []
    try:
        from cache import get_cached, save_cache, _file_key
        import os

        cached_orig = get_cached(fp)

        if cached_orig is not None:
            # Verify cached feature size matches current
            if cached_orig.shape[0] != FEATURE_COUNT:
                # Stale cache from old feature set — recompute
                pass
            else:
                results.append((cached_orig, label))
                if use_aug and label == 1:
                    aug_key        = _file_key(fp) + "_aug"
                    aug_cache_path = os.path.join("vad_cache", f"{aug_key}.npy")
                    if os.path.exists(aug_cache_path):
                        try:
                            aug_bundle = np.load(aug_cache_path)
                            if aug_bundle.shape[1] == FEATURE_COUNT:
                                for row in aug_bundle:
                                    results.append((row, label))
                                return results
                        except Exception:
                            pass
                    # Generate and cache augmentations
                    y_audio, sr = librosa.load(fp, sr=None, mono=True)
                    if np.isfinite(y_audio).all():
                        aug_feats = []
                        for y_aug, sr_aug in augment_audio(y_audio, sr):
                            try:
                                f = extract_features(y=y_aug, sr=sr_aug)
                                aug_feats.append(f)
                                results.append((f, label))
                            except Exception:
                                pass
                        if aug_feats:
                            os.makedirs("vad_cache", exist_ok=True)
                            np.save(aug_cache_path, np.array(aug_feats))
                return results

        # New file or stale cache — full pipeline
        y_audio, sr = librosa.load(fp, sr=None, mono=True)
        if not np.isfinite(y_audio).all():
            return []

        feats = extract_features(y=y_audio, sr=sr)
        save_cache(fp, feats)
        results.append((feats, label))

        if use_aug and label == 1:
            aug_key        = _file_key(fp) + "_aug"
            aug_cache_path = os.path.join("vad_cache", f"{aug_key}.npy")
            aug_feats = []
            for y_aug, sr_aug in augment_audio(y_audio, sr):
                try:
                    f = extract_features(y=y_aug, sr=sr_aug)
                    aug_feats.append(f)
                    results.append((f, label))
                except Exception:
                    pass
            if aug_feats:
                os.makedirs("vad_cache", exist_ok=True)
                np.save(aug_cache_path, np.array(aug_feats))

    except Exception:
        pass
    return results


def load_dataset_parallel(noise_path, human_path, use_aug, log_cb,
                           progress_cb, n_workers=4):
    import os, time
    all_tasks = []

    for label_dir, label, path in [('noise', 0, noise_path), ('human', 1, human_path)]:
        if not os.path.exists(path):
            log_cb(f"  Folder not found: {path}\n"); continue
        files = [f for f in os.listdir(path) if f.lower().endswith('.wav')]
        log_cb(f"  Found {len(files)} files in '{label_dir}'\n")
        for f in files:
            all_tasks.append((os.path.join(path, f), label, use_aug))

    total = len(all_tasks)
    if total == 0:
        return np.array([]), np.array([])

    X, y = [], []
    completed   = 0
    last_logged = 0
    t0          = time.time()

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_file, task): task
                   for task in all_tasks}
        for future in as_completed(futures):
            completed += 1
            try:
                for feats, label in future.result():
                    X.append(feats)
                    y.append(label)
            except Exception:
                pass
            progress_cb(completed / total * 0.55)
            if completed >= 5 and completed - last_logged >= 25:
                elapsed = time.time() - t0
                eta     = (elapsed / completed) * (total - completed)
                mins, secs = int(eta // 60), int(eta % 60)
                eta_str = f"{mins}m {secs}s" if mins > 0 else f"{secs}s"
                log_cb(f"  Loading [{completed}/{total}]  ETA: {eta_str}\n")
                last_logged = completed

    log_cb(f"  {total} files → {len(X)} total samples\n")
    return np.array(X), np.array(y)
