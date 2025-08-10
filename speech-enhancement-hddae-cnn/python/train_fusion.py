import argparse
import yaml
import numpy as np
import tensorflow as tf
from models.fusion_cnn import build_fusion_cnn

def load_dummy_fusion(freq_bins, time_frames, in_channels, n=256):
    X = np.random.rand(n, freq_bins, time_frames, in_channels).astype('float32')
    Y = np.random.rand(n, freq_bins, time_frames).astype('float32')
    return X, Y

def train(args):
    cfg = yaml.safe_load(open(args.config))
    freq = cfg['model']['freq_bins']
    tfm = cfg['model']['time_frames']
    channels = cfg['model']['in_channels']
    X, Y = load_dummy_fusion(freq, tfm, channels)
    model = build_fusion_cnn(in_channels=channels, freq_bins=freq, time_frames=tfm)
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss='mse')
    model.fit(X, Y, batch_size=args.batch_size, epochs=args.epochs, validation_split=0.1)
    os.makedirs('checkpoints', exist_ok=True)
    model.save('checkpoints/fusion_cnn.h5')
    print('Saved fusion checkpoint')

if __name__ == '__main__':
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/fusion.yaml')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    train(args)
