import numpy as np
import tflite_runtime.interpreter as tflite
import time

# Load the TFLite model
interpreter = tflite.Interpreter(model_path='sine_classifier.tflite')
interpreter.allocate_tensors()

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()


def classify_wave(wave_samples):
    """
    Classify a waveform.
    wave_samples: list or numpy array of 50 float values, will be normalised automatically.
    Returns: (label string, confidence score float)
    """
    wave = np.array(wave_samples, dtype=np.float32)
    mx = np.max(np.abs(wave))
    if mx > 0:
        wave = wave / mx
    inp = wave.reshape(1, 50)
    interpreter.set_tensor(input_details[0]['index'], inp)
    t0 = time.time()
    interpreter.invoke()
    ms = round((time.time() - t0) * 1000, 2)
    score = float(interpreter.get_tensor(output_details[0]['index'])[0][0])
    label = "SINE WAVE ✅" if score > 0.5 else "NOT a sine wave ❌"
    return label, score, ms


t = np.linspace(0, 4 * np.pi, 50)

test_cases = [
    ("Sine wave",      np.sin(2 * t)),
    ("Cosine wave",    np.cos(2 * t)),
    ("Square wave",    np.sign(np.sin(2 * t))),
    ("Triangle wave",  (2 / np.pi) * np.arcsin(np.sin(2 * t))),
    ("Sawtooth wave",  2 * ((2 * t / (2 * np.pi)) % 1) - 1),
    ("Random noise",   np.random.randn(50)),
    ("Linear ramp",    np.linspace(-1, 1, 50)),
]

print("\n" + "="*55)
print("  Sine Wave Classifier — Raspberry Pi Zero 2W")
print("="*55)

for name, wave in test_cases:
    label, score, ms = classify_wave(wave)
    print(f"\n  {name}")
    print(f"  → {label}")
    print(f"     Confidence : {score:.4f} ({round(score*100)}%)")
    print(f"     Inference  : {ms}ms")

print("\n" + "="*55)
print("  All tests complete!")
print("="*55 + "\n")
