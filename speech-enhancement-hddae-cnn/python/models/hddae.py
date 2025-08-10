import tensorflow as tf
from tensorflow.keras import layers, Model

class HighwayLayer(layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.H = layers.Dense(units, activation='relu')
        self.T = layers.Dense(units, activation='sigmoid')
    def call(self, x):
        h = self.H(x)
        t = self.T(x)
        return h * t + x * (1.0 - t)

def build_hddae(input_dim=257, hidden_units=[1024,1024,1024], dropout=0.2):
    inp = layers.Input(shape=(input_dim,), name='input')
    x = inp
    for u in hidden_units:
        x = layers.Dense(u, activation='relu')(x)
        x = layers.Dropout(dropout)(x)
    x = HighwayLayer(hidden_units[-1])(x)
    for u in reversed(hidden_units[:-1]):
        x = layers.Dense(u, activation='relu')(x)
    out = layers.Dense(input_dim, activation='relu', name='out')(x)
    return Model(inputs=inp, outputs=out, name='HDDAE')
