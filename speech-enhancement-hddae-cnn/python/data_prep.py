import argparse
import os
import librosa
import numpy as np
from features import stft_mag_phase
from tqdm import tqdm

def make_reverb(clean_wav, rir_wav):
    # simple convolution; expects numpy arrays
    from scipy.signal import fftconvolve
    return fftconvolve(clean_wav, rir_wav)[:len(clean_wav)]

def process(args):
    clean_dir = os.path.join(args.data_root, 'clean')
    rir_dir = os.path.join(args.data_root, 'rir')
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    clean_files = [f for f in os.listdir(clean_dir) if f.endswith('.wav')]
    rir_files = [f for f in os.listdir(rir_dir) if f.endswith('.wav')]
    for c in tqdm(clean_files):
        cpath = os.path.join(clean_dir, c)
        wav, sr = librosa.load(cpath, sr=args.sr)
        for r in rir_files:
            rpath = os.path.join(rir_dir, r)
            rir, _ = librosa.load(rpath, sr=args.sr)
            rev = make_reverb(wav, rir)
            mag, phase = stft_mag_phase(rev, sr=args.sr, n_fft=args.n_fft, hop_length=args.hop_length)
            np.save(os.path.join(out_dir, c.replace('.wav','') + '_' + r.replace('.wav','') + '.npy'), mag)
    print('Done')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--out', type=str, default='./data/features')
    parser.add_argument('--sr', type=int, default=16000)
    parser.add_argument('--n_fft', type=int, default=512)
    parser.add_argument('--hop_length', type=int, default=128)
    args = parser.parse_args()
    process(args)
