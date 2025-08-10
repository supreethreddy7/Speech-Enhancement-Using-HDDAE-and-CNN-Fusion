import tensorflow as tf
from tensorflow.keras import layers, Model

def build_fusion_cnn(in_channels=4, freq_bins=257, time_frames=11):
    inp = layers.Input(shape=(freq_bins, time_frames, in_channels))
    x = layers.Conv2D(64, (5,5), padding='same', activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(freq_bins * time_frames, activation='relu')(x)
    out = layers.Reshape((freq_bins, time_frames))(x)
    return Model(inputs=inp, outputs=out, name='FusionCNN')
