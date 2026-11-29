from pathlib import Path

import librosa
import numpy as np

SR = 2000
N_FFT = 1024
HOP_LENGTH = 128
N_MELS = 128
FIXED_DURATION_SECONDS = 2.0


def _fix_waveform_length(signal: np.ndarray, sr: int) -> np.ndarray:
    target_samples = int(FIXED_DURATION_SECONDS * sr)
    if len(signal) < target_samples:
        return np.pad(signal, (0, target_samples - len(signal)))
    return signal[:target_samples]


def extract_mel_features(
    signal: np.ndarray,
    sr: int,
    fixed_frames: int,
    *,
    already_fixed: bool = False,
) -> np.ndarray:
    if not already_fixed:
        signal = _fix_waveform_length(signal, sr)
    n_fft = min(N_FFT, len(signal))
    spectrogram = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_fft=n_fft, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

    n_frames = spectrogram_db.shape[1]
    if n_frames < fixed_frames:
        pad_width = fixed_frames - n_frames
        spectrogram_db = np.pad(
            spectrogram_db,
            ((0, 0), (0, pad_width)),
            mode="constant",
            constant_values=spectrogram_db.min(),
        )
    else:
        spectrogram_db = spectrogram_db[:, :fixed_frames]
    return spectrogram_db.flatten()


def extract_mfcc_features(
    signal: np.ndarray,
    sr: int,
    *,
    already_fixed: bool = False,
) -> np.ndarray:
    if not already_fixed:
        signal = _fix_waveform_length(signal, sr)
    n_fft = min(N_FFT, len(signal))
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=13,
        n_fft=n_fft,
        hop_length=HOP_LENGTH,
    )
    return mfcc.mean(axis=1)


def compute_fixed_frames(file_paths, percentile: int = 50) -> int:
    
    frame_counts = []
    for fp in file_paths:
        try:
            signal, _ = librosa.load(fp, sr=SR)
            signal = _fix_waveform_length(signal, SR)
            n_fft = min(N_FFT, len(signal))
            frame_counts.append(1 + max(0, (len(signal) - n_fft) // HOP_LENGTH))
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
    return extract_mel_features(signal, sr, fixed_frames), duration_seconds