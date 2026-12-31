import os
import sys
import numpy as np
import librosa
from tqdm import tqdm

SAMPLE_RATE = 16000
DURATION = 3.0
MAX_LEN = int(SAMPLE_RATE * DURATION)

N_MFCC = 40
N_FFT = 512
HOP_LENGTH = 160
USE_DELTAS = True  # True -> إضافة Delta و Delta-Delta (120 قناة)
AUDIO_EXTS = (".flac", ".wav")
DEFAULT_DIR = r"C:\Users\Hamza\Desktop\semnar 1\deepfake_audio_dataset_jay15k"


def prompt_folder_and_limit():
    # قراءة مسار المجلد والحد الأقصى (اختياري) مع قيم افتراضية
    if len(sys.argv) >= 2 and sys.argv[1].strip():
        base_dir = sys.argv[1].strip().strip('"').strip("'")
    else:
        raw_dir = input(f"Enter dataset folder path [{DEFAULT_DIR}]: ").strip().strip('"').strip("'")
        base_dir = raw_dir if raw_dir else DEFAULT_DIR

    limit = None
    if len(sys.argv) >= 3 and sys.argv[2].strip():
        limit = int(sys.argv[2].strip())
    else:
        raw_limit = input("Max samples limit (press Enter for all): ").strip()
        if raw_limit:
            limit = int(raw_limit)

    return base_dir, limit


def extract_mfcc_features(file_path):
    y, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    if len(y) < MAX_LEN:
        y = np.pad(y, (0, MAX_LEN - len(y)), mode="constant")
    else:
        y = y[:MAX_LEN]

    mfcc = librosa.feature.mfcc(
        y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )

    if USE_DELTAS:
        delta1 = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        feat = np.concatenate([mfcc, delta1, delta2], axis=0)
    else:
        feat = mfcc

    # تطبيع بسيط لكل عينة لتثبيت المصفوفات
    mean = np.mean(feat, axis=1, keepdims=True)
    std = np.std(feat, axis=1, keepdims=True) + 1e-8
    return ((feat - mean) / std).astype(np.float32)


def find_audio_index(base_dir):
    index = {}
    for root, _, files in os.walk(base_dir):
        for fn in files:
            if fn.lower().endswith(AUDIO_EXTS):
                stem = os.path.splitext(fn)[0]
                index.setdefault(stem, os.path.join(root, fn))
    return index


def find_protocol_file(base_dir):
    for root, _, files in os.walk(base_dir):
        for fn in sorted(files):
            low = fn.lower()
            if low.endswith(".txt") and ("protocol" in low or "cm" in low or "trl" in low or "scp" in low):
                return os.path.join(root, fn)
    return None


def load_from_protocol(protocol_path, audio_index, limit=None):
    samples = []
    with open(protocol_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue

            label = None
            for token in reversed(parts):
                t = token.lower()
                if t in ("bonafide", "real", "target"):
                    label = 1
                    break
                if t in ("spoof", "fake"):
                    label = 0
                    break
            if label is None:
                continue

            utt_id = None
            for token in parts:
                if token in audio_index:
                    utt_id = token
                    break
            if utt_id is None and len(parts) >= 2 and parts[1] in audio_index:
                utt_id = parts[1]

            if utt_id:
                samples.append((audio_index[utt_id], label))
                if limit and len(samples) >= limit:
                    break
    return samples


def load_from_folders(base_dir, limit_per_class=None):
    samples = []
    counts = {0: 0, 1: 0}
    for root, _, files in os.walk(base_dir):
        root_l = root.lower()
        label = None
        if "bonafide" in root_l or "real" in root_l:
            label = 1
        elif "spoof" in root_l or "fake" in root_l:
            label = 0
        if label is None:
            continue

        audio_files = sorted(
            os.path.join(root, fn) for fn in files if fn.lower().endswith(AUDIO_EXTS)
        )
        for fp in audio_files:
            if limit_per_class and counts[label] >= limit_per_class:
                break
            samples.append((fp, label))
            counts[label] += 1
    return samples


def main():
    base_dir, limit = prompt_folder_and_limit()
    if not base_dir or not os.path.isdir(base_dir):
        print(f"Invalid folder path: {base_dir}")
        return

    audio_index = find_audio_index(base_dir)
    protocol_path = find_protocol_file(base_dir)

    if protocol_path and audio_index:
        print(f"Using protocol: {protocol_path}")
        samples = load_from_protocol(protocol_path, audio_index, limit=limit)
    else:
        print("Protocol not detected; scanning bonafide/spoof or real/fake folders...")
        per_class = (limit // 2) if limit else None
        samples = load_from_folders(base_dir, limit_per_class=per_class)

    if not samples:
        print("No valid audio samples found in the selected folder.")
        return

    X_list, y_list = [], []
    for file_path, label in tqdm(samples, desc="Extracting MFCC"):
        try:
            X_list.append(extract_mfcc_features(file_path))
            y_list.append(label)
        except Exception as e:
            print(f"Skipped {file_path}: {e}")

    if not X_list:
        print("Failed to extract features for all files.")
        return

    # توحيد الطول الزمني في حال تفاوتت إطارات التقطيع
    target_t = max(f.shape[1] for f in X_list)
    X = np.stack(
        [np.pad(f, ((0, 0), (0, max(0, target_t - f.shape[1]))), mode="constant")[:, :target_t] for f in X_list],
        axis=0,
    )[..., np.newaxis]
    y = np.array(y_list, dtype=np.int64)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    np.save(os.path.join(out_dir, "X_mfcc.npy"), X)
    np.save(os.path.join(out_dir, "y_mfcc.npy"), y)

    print(f"Saved X_mfcc.npy: {X.shape}")
    print(f"Saved y_mfcc.npy: {y.shape}")
    print(f"Counts (0=spoof/fake, 1=bonafide/real): {np.bincount(y, minlength=2)}")


if __name__ == "__main__":
    main()