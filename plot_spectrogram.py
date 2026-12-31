import os
import sys
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

SAMPLE_RATE = 16000
DURATION = 3.0
N_FFT = 512
HOP_LENGTH = 160
N_MELS = 128
AUDIO_EXTS = (".flac", ".wav", ".mp3", ".opus", ".ogg", ".m4a")
DEFAULT_DIR = r"C:\Users\Hamza\Desktop\semnar 1\deepfake_audio_dataset_jay15k"


def prompt_folder_path():
    # قراءة مسار المجلد من سطر الأوامر أو طلبه تفاعلياً مع قيمة افتراضية
    if len(sys.argv) >= 2 and sys.argv[1].strip():
        folder = sys.argv[1].strip().strip('"').strip("'")
    else:
        raw = input(f"Enter dataset/audio folder path [{DEFAULT_DIR}]: ").strip().strip('"').strip("'")
        folder = raw if raw else DEFAULT_DIR
    return folder


def find_sample_files(base_dir):
    real_file = None
    fake_file = None

    # البحث داخل المجلدات الفرعية مثل real/bonafide و fake/spoof
    for root, _, files in os.walk(base_dir):
        files = sorted(f for f in files if f.lower().endswith(AUDIO_EXTS))
        if not files:
            continue
        root_l = root.lower()
        if real_file is None and ("real" in root_l or "bonafide" in root_l):
            real_file = os.path.join(root, files[0])
        if fake_file is None and ("fake" in root_l or "spoof" in root_l):
            fake_file = os.path.join(root, files[0])
        if real_file and fake_file:
            break

    # احتياط إذا كانت الملفات في نفس المجلد بأسماء تدل على الفئة
    if not real_file or not fake_file:
        all_audio = []
        for root, _, files in os.walk(base_dir):
            for f in sorted(files):
                if f.lower().endswith(AUDIO_EXTS):
                    all_audio.append(os.path.join(root, f))
        for p in all_audio:
            name = os.path.basename(p).lower()
            if real_file is None and ("real" in name or "bonafide" in name):
                real_file = p
            if fake_file is None and ("fake" in name or "spoof" in name):
                fake_file = p
        if real_file is None and len(all_audio) >= 1:
            real_file = all_audio[0]
        if fake_file is None and len(all_audio) >= 2:
            fake_file = all_audio[1]

    return real_file, fake_file


def load_fixed_audio(file_path):
    target_len = int(SAMPLE_RATE * DURATION)
    y, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        y = y[:target_len]
    return y


def compute_specs(y):
    stft_db = librosa.amplitude_to_db(
        np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)), ref=np.max
    )
    mel_db = librosa.power_to_db(
        librosa.feature.melspectrogram(
            y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, fmax=8000
        ),
        ref=np.max,
    )
    return stft_db, mel_db


def main():
    base_dir = prompt_folder_path()
    if not base_dir or not os.path.isdir(base_dir):
        print(f"Invalid folder path: {base_dir}")
        return

    real_path, fake_path = find_sample_files(base_dir)
    if not real_path or not fake_path or not os.path.exists(real_path) or not os.path.exists(fake_path):
        print("Could not find both REAL/BONAFIDE and FAKE/SPOOF audio samples.")
        return

    y_real = load_fixed_audio(real_path)
    y_fake = load_fixed_audio(fake_path)

    real_stft, real_mel = compute_specs(y_real)
    fake_stft, fake_mel = compute_specs(y_fake)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    panels = [
        (axes[0, 0], real_stft, "hz", "REAL / BONAFIDE - STFT (dB)"),
        (axes[0, 1], real_mel, "mel", "REAL / BONAFIDE - Log-Mel (dB)"),
        (axes[1, 0], fake_stft, "hz", "FAKE / SPOOF - STFT (dB)"),
        (axes[1, 1], fake_mel, "mel", "FAKE / SPOOF - Log-Mel (dB)"),
    ]

    for ax, spec, y_axis, title in panels:
        img = librosa.display.specshow(
            spec, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis=y_axis, ax=ax
        )
        ax.set_title(title)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")

    plt.tight_layout()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "real_vs_fake_spectrogram.png")
    plt.savefig(out_path, dpi=200)
    plt.show()

    print(f"REAL file : {real_path}")
    
    print(f"FAKE file : {fake_path}")
    print(f"Saved     : {out_path}")


if __name__ == "__main__":
    main()