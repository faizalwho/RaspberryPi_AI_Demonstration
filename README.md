# Sine Wave Classifier on Raspberry Pi Zero 2W

A lightweight AI model that runs inference on a **Raspberry Pi Zero 2W** (512MB RAM, 1GHz quad-core) to classify waveforms in real time. Includes a live web dashboard to visualise results and send custom waveforms to the Pi.

---

## Project Structure

```
sine-classifier-pi/
├── pi/
│   ├── train_sine_classifier.py   # Train the model (run on PC)
│   ├── run_inference.py           # Standalone inference test (run on Pi)
│   └── stream_server.py          # Flask streaming server (run on Pi)
├── dashboard/
│   └── dashboard.html            # Live web dashboard (open on PC)
└── README.md
```

---

## How It Works

1. A tiny neural network (Dense 50→16→8→1) is trained on synthetic waveforms on your PC
2. The model is converted to **TensorFlow Lite** (~10KB) for edge deployment
3. The TFLite model runs on the Pi Zero 2W using `tflite-runtime`
4. A **Flask server** on the Pi streams inference results via Server-Sent Events (SSE)
5. A **browser dashboard** on your PC visualises results live and lets you send custom waveforms

---

## Requirements

### PC (training)
- Python 3.x
- `tensorflow`, `numpy`

### Raspberry Pi Zero 2W
- Raspberry Pi OS Lite (32-bit)
- Python 3.x
- `tflite-runtime`, `flask`, `numpy`

---

## Setup

### 1. Flash the Pi

Use [Raspberry Pi Imager](https://www.raspberrypi.com/software/) to flash **Raspberry Pi OS Lite (32-bit)**.
In the Imager settings, enable SSH and configure your Wi-Fi credentials.

### 2. Increase swap on the Pi

```bash
sudo dphys-swapfile swapoff
sudo nano /etc/dphys-swapfile   # set CONF_SWAPSIZE=512
sudo dphys-swapfile setup
sudo dphys-swapfile swapon
```

### 3. Install Pi dependencies

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-numpy
pip3 install tflite-runtime flask --break-system-packages
```

### 4. Train the model (on your PC)

```bash
pip install tensorflow numpy
python pi/train_sine_classifier.py
```

This produces `sine_classifier.tflite`.

### 5. Copy model to Pi

```bash
scp sine_classifier.tflite pi@raspberrypi.local:~/
```

### 6. Test inference on the Pi

```bash
python3 run_inference.py
```

### 7. Start the Flask server on the Pi

```bash
python3 stream_server.py
```

### 8. Open the dashboard

Open `dashboard/dashboard.html` in your browser, enter `raspberrypi.local:5000` and click **Connect**.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/stream` | SSE stream of inference results (every 1.5s) |
| POST | `/classify` | Classify a custom waveform |
| GET | `/health` | Health check |

### POST `/classify` example

```bash
curl -X POST http://raspberrypi.local:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"wave": [0.0, 0.5, 0.87, ...], "kind": "custom"}'
```

---

## Model Details

| Property | Value |
|----------|-------|
| Architecture | Dense 50 → 16 → 8 → 1 |
| Input | 50-sample normalised waveform |
| Output | Sigmoid probability (>0.5 = sine) |
| Model size | ~5–15 KB |
| Inference time | ~2–5ms on Pi Zero 2W |
| Framework | TensorFlow Lite |

---

## Waveforms Supported

- Sine / Cosine
- Square
- Triangle
- Sawtooth
- Chirp (frequency sweep)
- Dampened sine
- Random noise
- Custom (any 50-point array)

---

## Hardware

- **Board**: Raspberry Pi Zero 2W
- **CPU**: Quad-core ARM Cortex-A53 @ 1GHz
- **RAM**: 512MB LPDDR2
- **Storage**: microSD (≥8GB recommended)

---

## License

MIT
