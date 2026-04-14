from flask import Flask, Response, jsonify, request
import numpy as np
import tflite_runtime.interpreter as tflite
import json, time, math, random

app = Flask(__name__)

# Load TFLite model once at startup
interpreter = tflite.Interpreter(model_path='sine_classifier.tflite')
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()


def classify(wave):
    """Run inference on a normalised 50-point wave. Returns (score, ms)."""
    inp = np.array(wave, dtype=np.float32).reshape(1, 50)
    interpreter.set_tensor(input_details[0]['index'], inp)
    t0 = time.time()
    interpreter.invoke()
    ms = round((time.time() - t0) * 1000, 2)
    score = float(interpreter.get_tensor(output_details[0]['index'])[0][0])
    return score, ms


def generate_wave(kind, n=50):
    """Generate a synthetic waveform of length n."""
    t     = [i / n * 4 * math.pi for i in range(n)]
    freq  = random.uniform(0.8, 2.5)
    phase = random.uniform(0, 2 * math.pi)

    if kind == 'sine':
        wave = [math.sin(freq * x + phase) for x in t]
    elif kind == 'cosine':
        wave = [math.cos(freq * x + phase) for x in t]
    elif kind == 'square':
        wave = [math.copysign(1, math.sin(freq * x)) for x in t]
    elif kind == 'triangle':
        wave = [(2 / math.pi) * math.asin(math.sin(freq * x)) for x in t]
    elif kind == 'sawtooth':
        wave = [2 * ((freq * x / (2 * math.pi)) % 1) - 1 for x in t]
    elif kind == 'chirp':
        wave = [math.sin((0.5 + i / n * 2) * t[i]) for i in range(n)]
    elif kind == 'dampened':
        wave = [math.exp(-i / n * 3) * math.sin(freq * t[i]) for i in range(n)]
    else:  # noise
        wave = [random.uniform(-1, 1) for _ in t]

    mx = max(abs(v) for v in wave)
    return [v / mx for v in wave] if mx else wave


def event_stream():
    """Generator that yields SSE events every 1.5 seconds."""
    kinds = ['sine', 'cosine', 'square', 'triangle', 'sawtooth', 'noise']
    while True:
        kind  = random.choice(kinds)
        wave  = generate_wave(kind)
        score, ms = classify(wave)
        payload = json.dumps({
            'wave':    wave,
            'score':   round(score, 4),
            'ms':      ms,
            'kind':    kind,
            'is_sine': score > 0.5,
            'ts':      round(time.time() * 1000)
        })
        yield f"data: {payload}\n\n"
        time.sleep(1.5)


@app.route('/stream')
def stream():
    """Server-Sent Events endpoint — streams inference results."""
    return Response(
        event_stream(),
        mimetype='text/event-stream',
        headers={
            'Access-Control-Allow-Origin': '*',
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no'
        }
    )


@app.route('/classify', methods=['POST'])
def classify_endpoint():
    """
    Classify a custom waveform sent as JSON.
    Body: { "wave": [50 floats], "kind": "optional label" }
    """
    data = request.get_json()
    wave = data.get('wave')
    kind = data.get('kind', 'custom')

    if not wave or len(wave) != 50:
        return jsonify({'error': f'wave must be a list of 50 floats, got {len(wave) if wave else 0}'}), 400

    wave = [float(v) for v in wave]
    mx   = max(abs(v) for v in wave)
    if mx > 0:
        wave = [v / mx for v in wave]

    score, ms = classify(wave)
    return jsonify({
        'kind':    kind,
        'score':   round(score, 4),
        'is_sine': score > 0.5,
        'ms':      ms
    })


@app.route('/health')
def health():
    """Simple health check."""
    return jsonify({'status': 'ok', 'model': 'sine_classifier.tflite'})


if __name__ == '__main__':
    print("Starting Sine Classifier server on port 5000...")
    print("Endpoints: /stream  /classify  /health")
    app.run(host='0.0.0.0', port=5000)
