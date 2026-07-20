"""
preprocessing.py — Audio loading, feature extraction, dataset building, and augmentation.

CatMeows dataset: 440 mono PCM .wav files, ~1–3s, sampled at 8000 Hz.
Contexts: Food (F), Isolation (I), Brushing (B).

Filename convention (CatMeows):
    cat{ID}_{context_code}_{clip_number}.wav
    e.g. "cat12_F_03.wav" → cat 12, Food context, clip 3

    Context codes:  F = Food,  I = Isolation,  B = Brushing
"""

import os
import re
import numpy as np
import librosa

# ── Constants ──────────────────────────────────────────────────────────────────
SR = 8000           # Native sample rate of CatMeows dataset
DURATION = 3        # Fixed clip length in seconds
N_MELS = 128        # Mel-spectrogram frequency bins
HOP_LENGTH = 512    # Hop length for STFT (controls time resolution)
N_FFT = 1024        # FFT window size

# Label mapping: context code → integer class
LABEL_MAP = {"F": 0, "I": 1, "B": 2}
LABEL_NAMES = ["Food", "Isolation", "Brushing"]


# ── Audio Loading ──────────────────────────────────────────────────────────────
def load_fixed_length(path, sr=SR, duration=DURATION):
    """
    Load an audio file and pad/trim to a fixed length.

    Parameters
    ----------
    path : str
        Path to the .wav file.
    sr : int
        Target sample rate.
    duration : int or float
        Target duration in seconds.

    Returns
    -------
    y : np.ndarray
        Audio time-series of length (sr * duration).
    """
    y, _ = librosa.load(path, sr=sr)
    target_len = sr * duration
    if len(y) > target_len:
        y = y[:target_len]
    else:
        y = np.pad(y, (0, max(0, target_len - len(y))))
    return y


# ── Feature Extraction ────────────────────────────────────────────────────────
def to_melspectrogram(y, sr=SR, n_mels=N_MELS):
    """
    Convert a waveform to a normalised log-mel-spectrogram.

    The output is scaled to [0, 1] — suitable for CNN input.

    Parameters
    ----------
    y : np.ndarray
        Audio time-series.
    sr : int
        Sample rate.
    n_mels : int
        Number of mel bands.

    Returns
    -------
    mel_db : np.ndarray
        2-D array of shape (n_mels, time_frames), values in [0, 1].
    """
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # Min-max normalise to [0, 1]
    mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    return mel_db


# ── Filename Parsing ──────────────────────────────────────────────────────────
def parse_label_from_filename(fname):
    """
    Extract the context label code from a CatMeows filename.

    Tries several patterns to be robust across dataset mirrors:
      - "cat12_F_03.wav"  →  "F"
      - "F_cat12_03.wav"  →  "F"
      - Folder-based: file inside a subfolder named "Food", "Isolation", "Brushing"

    Returns None if no label can be parsed.
    """
    base = os.path.splitext(fname)[0]

    # Pattern 1: catID_CONTEXT_clip  e.g. "cat12_F_03"
    m = re.match(r"cat\d+_([FIB])_", base, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # Pattern 2: CONTEXT_catID_clip  e.g. "F_cat12_03"
    m = re.match(r"([FIB])_", base, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # Pattern 3: look for a standalone F, I, or B token separated by underscores
    tokens = base.split("_")
    for t in tokens:
        if t.upper() in ("F", "I", "B"):
            return t.upper()

    return None


def parse_label_from_path(filepath):
    """
    Extract the label from a full file path, checking both filename and parent
    directory name (for mirrors that use folder-based organisation).
    """
    fname = os.path.basename(filepath)
    label = parse_label_from_filename(fname)
    if label is not None:
        return label

    # Fallback: check parent directory name
    parent = os.path.basename(os.path.dirname(filepath))
    dir_map = {
        "food": "F",
        "isolation": "I",
        "brushing": "B",
        "brush": "B",
    }
    return dir_map.get(parent.lower())


# ── Dataset Building ──────────────────────────────────────────────────────────
def collect_wav_files(data_dir):
    """
    Recursively collect all .wav file paths under data_dir.
    """
    wav_files = []
    for root, _dirs, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(".wav"):
                wav_files.append(os.path.join(root, f))
    return sorted(wav_files)


def build_dataset(data_dir, label_map=None):
    """
    Load all .wav files from data_dir, extract mel-spectrograms, and return
    numpy arrays ready for CNN training.

    Parameters
    ----------
    data_dir : str
        Root directory containing .wav files (can be nested).
    label_map : dict or None
        Mapping from context code (str) to integer class.
        Defaults to LABEL_MAP if not provided.

    Returns
    -------
    X : np.ndarray, shape (N, n_mels, time_frames, 1)
    y : np.ndarray, shape (N,)
    """
    if label_map is None:
        label_map = LABEL_MAP

    wav_files = collect_wav_files(data_dir)
    X, labels = [], []
    skipped = []

    for fpath in wav_files:
        label_code = parse_label_from_path(fpath)
        if label_code is None or label_code not in label_map:
            skipped.append(fpath)
            continue
        audio = load_fixed_length(fpath)
        spec = to_melspectrogram(audio)
        X.append(spec)
        labels.append(label_map[label_code])

    if skipped:
        print(f"[preprocessing] Skipped {len(skipped)} files (no valid label):")
        for s in skipped[:5]:
            print(f"  - {os.path.basename(s)}")
        if len(skipped) > 5:
            print(f"  ... and {len(skipped) - 5} more")

    X = np.array(X)[..., np.newaxis]   # (N, n_mels, time, 1)
    y = np.array(labels)

    print(f"[preprocessing] Dataset built: X={X.shape}, y={y.shape}")
    print(f"  Class distribution: { {LABEL_NAMES[i]: int((y==i).sum()) for i in range(len(LABEL_NAMES))} }")
    return X, y


# ── Data Augmentation ─────────────────────────────────────────────────────────
def augment_audio(y, sr=SR):
    """
    Apply a random audio-domain augmentation to a waveform.

    Augmentations:
        - Additive Gaussian noise
        - Random time shift (circular roll)
        - No-op (identity)

    Parameters
    ----------
    y : np.ndarray
        Audio time-series.
    sr : int
        Sample rate.

    Returns
    -------
    y_aug : np.ndarray
        Augmented audio time-series (same length).
    """
    choice = np.random.choice(["noise", "shift", "none"])
    if choice == "noise":
        noise_level = np.random.uniform(0.002, 0.008)
        y = y + np.random.normal(0, noise_level, y.shape)
    elif choice == "shift":
        max_shift = int(sr * 0.2)
        shift = np.random.randint(-max_shift, max_shift)
        y = np.roll(y, shift)
    return y


def spec_augment(spec, freq_mask=10, time_mask=8):
    """
    Apply SpecAugment-style masking to a spectrogram.

    Parameters
    ----------
    spec : np.ndarray
        2-D spectrogram array (freq, time).
    freq_mask : int
        Maximum width of frequency mask.
    time_mask : int
        Maximum width of time mask.

    Returns
    -------
    spec : np.ndarray
        Masked spectrogram (same shape).
    """
    spec = spec.copy()
    n_freq, n_time = spec.shape

    # Frequency mask
    if n_freq > freq_mask:
        f0 = np.random.randint(0, n_freq - freq_mask)
        spec[f0:f0 + freq_mask, :] = 0

    # Time mask
    if n_time > time_mask:
        t0 = np.random.randint(0, n_time - time_mask)
        spec[:, t0:t0 + time_mask] = 0

    return spec


def augment_dataset(X, y, augment_factor=2):
    """
    Create augmented copies of the training data.

    For each original sample, produce `augment_factor` augmented versions by:
      1. Decoding the spectrogram back to raw features isn't practical, so we
         apply SpecAugment directly on the spectrogram.
      2. Optionally, we could rebuild from audio, but we work on specs here
         for efficiency.

    Parameters
    ----------
    X : np.ndarray, shape (N, freq, time, 1)
    y : np.ndarray, shape (N,)
    augment_factor : int
        Number of augmented copies per original sample.

    Returns
    -------
    X_aug : np.ndarray
    y_aug : np.ndarray
    """
    X_aug_list = [X]
    y_aug_list = [y]

    for _ in range(augment_factor):
        X_new = np.array([spec_augment(x[:, :, 0])[..., np.newaxis] for x in X])
        X_aug_list.append(X_new)
        y_aug_list.append(y.copy())

    X_aug = np.concatenate(X_aug_list, axis=0)
    y_aug = np.concatenate(y_aug_list, axis=0)

    # Shuffle
    perm = np.random.permutation(len(X_aug))
    return X_aug[perm], y_aug[perm]
