import numpy as np, sounddevice as sd
audio = sd.rec(3 * 16000, samplerate=16000, channels=1, dtype="float32"); sd.wait()
print("RMS:", float(np.sqrt(np.mean(audio ** 2))))