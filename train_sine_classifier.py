import numpy as np
import tensorflow as tf

# --- Generate training data ---
# Sine/cosine waves → label 1
# Noise/linear/square/triangle/sawtooth → label 0

def generate_sine(n=300):
    t = np.linspace(0, 4 * np.pi, 50)
    waves = []
    for _ in range(n):
        freq  = np.random.uniform(0.5, 3.0)
        amp   = np.random.uniform(0.5, 2.0)
        phase = np.random.uniform(0, 2 * np.pi)
        kind  = np.random.choice(['sine', 'cosine'])
        if kind == 'sine':
            wave = amp * np.sin(freq * t + phase)
        else:
            wave = amp * np.cos(freq * t + phase)
        waves.append(wave)
    return np.array(waves)

def generate_non_sine(n=300):
    samples = []
    for _ in range(n):
        kind = np.random.choice(['noise', 'linear', 'square', 'triangle', 'sawtooth'])
        t = np.linspace(0, 4 * np.pi, 50)
        freq = np.random.uniform(0.5, 3.0)
        if kind == 'noise':
            s = np.random.randn(50)
        elif kind == 'linear':
            s = np.linspace(-1, 1, 50) * np.random.uniform(0.5, 2)
        elif kind == 'square':
            s = np.sign(np.sin(freq * t))
        elif kind == 'triangle':
            s = (2 / np.pi) * np.arcsin(np.sin(freq * t))
        else:
            s = 2 * ((freq * t / (2 * np.pi)) % 1) - 1
        samples.append(s)
    return np.array(samples)


X_sine  = generate_sine(500)
X_other = generate_non_sine(500)

X = np.vstack([X_sine, X_other]).astype(np.float32)
y = np.array([1] * 500 + [0] * 500, dtype=np.float32)

# Normalize each sample to [-1, 1]
X = X / np.max(np.abs(X), axis=1, keepdims=True)

# Shuffle
idx = np.random.permutation(len(X))
X, y = X[idx], y[idx]

# --- Build a tiny model ---
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(50,)),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(8,  activation='relu'),
    tf.keras.layers.Dense(1,  activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

model.fit(X, y, epochs=30, batch_size=32, validation_split=0.2)

# --- Convert to TFLite ---
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open('sine_classifier.tflite', 'wb') as f:
    f.write(tflite_model)

print(f"\n✅ Model saved as sine_classifier.tflite")
print(f"   Model size: {len(tflite_model) / 1024:.1f} KB")
