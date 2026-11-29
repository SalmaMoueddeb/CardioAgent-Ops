"""Tests unitaires pour le module audio_engine/features.py."""

from __future__ import annotations

import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

from audio_engine.features import (
    FIXED_DURATION_SECONDS,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SR,
    _fix_waveform_length,
    compute_fixed_frames,
    extract_mel_feature,
    extract_mel_features,
    extract_mfcc_features,
)


def test_fix_waveform_length_short_padding():
    """Un signal plus court que 2.0s doit être complété par des zéros à droite."""
    short_signal = np.ones(1000, dtype=np.float32)
    fixed = _fix_waveform_length(short_signal, SR)
    assert len(fixed) == int(FIXED_DURATION_SECONDS * SR)
    assert np.all(fixed[:1000] == 1)
    assert np.all(fixed[1000:] == 0)


def test_fix_waveform_length_long_truncation():
    """Un signal plus long que 2.0s doit être tronqué à 2.0s."""
    long_signal = np.arange(8000, dtype=np.float32)
    fixed = _fix_waveform_length(long_signal, SR)
    assert len(fixed) == int(FIXED_DURATION_SECONDS * SR)
    assert np.array_equal(fixed, long_signal[: int(FIXED_DURATION_SECONDS * SR)])


def test_fix_waveform_length_exact():
    """Un signal ayant exactement la durée cible doit rester inchangé."""
    exact_signal = np.ones(int(FIXED_DURATION_SECONDS * SR), dtype=np.float32)
    fixed = _fix_waveform_length(exact_signal, SR)
    assert np.array_equal(fixed, exact_signal)


def test_extract_mel_features_shape(dummy_audio_signal: np.ndarray):
    """Vérifie les dimensions de sortie du Mel-spectrogramme aplati."""
    fixed_frames = 24
    features = extract_mel_features(dummy_audio_signal, SR, fixed_frames=fixed_frames)
    expected_dim = N_MELS * fixed_frames
    assert features.shape == (expected_dim,)
    assert not np.isnan(features).any()
    assert not np.isinf(features).any()


def test_extract_mel_features_padding_frames(dummy_audio_signal: np.ndarray):
    """Vérifie que le padding temporel fonctionne si fixed_frames est grand."""
    fixed_frames = 100
    features = extract_mel_features(dummy_audio_signal, SR, fixed_frames=fixed_frames)
    assert features.shape == (N_MELS * fixed_frames,)


def test_extract_mfcc_features_shape(dummy_audio_signal: np.ndarray):
    """L'extraction MFCC doit renvoyer un vecteur de moyenne de taille 13."""
    mfcc = extract_mfcc_features(dummy_audio_signal, SR)
    assert mfcc.shape == (13,)
    assert not np.isnan(mfcc).any()


def test_compute_fixed_frames_and_extract_feature(dummy_wav_bytes: bytes):
    """Teste le calcul des frames médianes et l'extraction de feature depuis un fichier."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(dummy_wav_bytes)
        tmp_path = Path(tmp.name)

    try:
        frames = compute_fixed_frames([tmp_path], percentile=50)
        assert isinstance(frames, int)
        assert frames > 0

        feat, duration = extract_mel_feature(tmp_path, fixed_frames=frames)
        assert feat.shape == (N_MELS * frames,)
        assert abs(duration - 2.0) < 0.1
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
