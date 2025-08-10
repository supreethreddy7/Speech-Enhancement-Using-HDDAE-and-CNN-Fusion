import numpy as np
import librosa

def stft_mag_phase(wav, sr=16000, n_fft=512, hop_length=128, win_length=512):
    stft = librosa.stft(wav, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window='hann')
    mag = np.abs(stft)
    phase = np.angle(stft)
    return mag, phase

def istft_from_mag_phase(mag, phase, hop_length=128, win_length=512):
    complex_spec = mag * np.exp(1j * phase)
    wav = librosa.istft(complex_spec, hop_length=hop_length, win_length=win_length, window='hann')
    return wav
