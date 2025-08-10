import os
import numpy as np
import soundfile as sf

def save_wav(path, wav, sr=16000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, wav.astype(np.float32), sr)
