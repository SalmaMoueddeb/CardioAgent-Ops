from pathlib import Path

import librosa
import numpy as np

SR = 2000
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128


def compute_fixed_frames(file_paths, percentile: int = 50) -> int:
    
    frame_counts = []
    for fp in file_paths:
        try:
            signal, _ = librosa.load(fp, sr=SR)
            frame_counts.append(1 + len(signal) // HOP_LENGTH)
        except Exception as exc:
            print(f"Ignore {fp}: {exc}")

    fixed_frames = int(np.percentile(frame_counts, percentile))
    print(
        f"Frames temporelles (sur {len(frame_counts)} fichiers) -> "
        f"min={min(frame_counts)} median={int(np.median(frame_counts))} "
        f"max={max(frame_counts)} | fixed_frames retenu: {fixed_frames}"
    )
    return fixed_frames


def extract_mel_feature(source, fixed_frames: int):
    signal, sr = librosa.load(source, sr=SR)
    duration_seconds = round(len(signal) / sr, 2)

    S = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    S_db = librosa.power_to_db(S, ref=np.max)

    n_frames = S_db.shape[1]
    if n_frames < fixed_frames:
        pad_width = fixed_frames - n_frames
        S_db = np.pad(S_db, ((0, 0), (0, pad_width)), mode="constant", constant_values=S_db.min())
    else:
        S_db = S_db[:, :fixed_frames]

    return S_db.flatten(), duration_seconds