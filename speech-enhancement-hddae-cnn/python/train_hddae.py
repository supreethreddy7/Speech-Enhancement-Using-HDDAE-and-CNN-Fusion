import argparse
import yaml
import numpy as np
import tensorflow as tf
from models.hddae import build_hddae

def load_dummy_dataset(input_dim, n=1024):
    X = np.random.rand(n, input_dim).astype('float32')
    Y = np.random.rand(n, input_dim).astype('float32')
    return X, Y

def train(args):
    cfg = yaml.safe_load(open(args.config))
    input_dim = cfg['model']['input_dim']
    X, Y = load_dummy_dataset(input_dim)
    model = build_hddae(input_dim=input_dim, hidden_units=cfg['model']['hidden_units'])
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss='mse')
    model.fit(X, Y, batch_size=args.batch_size, epochs=args.epochs, validation_split=0.1)
    os.makedirs('checkpoints', exist_ok=True)
    model.save('checkpoints/hddae_cond1.h5')
    print('Saved hddae checkpoint')

if __name__ == '__main__':
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/hddae_cond1.yaml')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    train(args)
