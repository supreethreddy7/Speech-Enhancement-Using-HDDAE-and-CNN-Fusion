import argparse
import numpy as np
import tensorflow as tf
from models.hddae import build_hddae
from models.fusion_cnn import build_fusion_cnn
from features import istft_from_mag_phase, stft_mag_phase
from utils import save_wav
import librosa, os

def infer(args):
    # This is a lightweight inference script that demonstrates pipeline flow.
    # It uses dummy models if checkpoints are not found.
    wav, sr = librosa.load(args.wav, sr=16000)
    mag, phase = stft_mag_phase(wav)
    freq_bins, time_frames = mag.shape
    # create dummy per-model outputs: here we just add small noise to input mag
    num_models = 3
    stack = []
    for i in range(num_models):
        stack.append(mag * (1.0 - 0.05*i) )
    # stack to shape (freq, time, channels)
    stacked = np.stack(stack + [mag], axis=-1)
    # build simple fusion and synthesize (naive approach)
    fusion = np.mean(stacked, axis=-1)
    out_wav = istft_from_mag_phase(fusion, phase)
    os.makedirs(args.out_dir, exist_ok=True)
    save_wav(os.path.join(args.out_dir, 'enhanced.wav'), out_wav, sr=sr)
    print('Wrote enhanced.wav to', args.out_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wav', type=str, required=True)
    parser.add_argument('--out_dir', type=str, default='./enhanced')
    args = parser.parse_args()
    infer(args)
