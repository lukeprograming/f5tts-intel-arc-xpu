# F5-TTS on Intel Arc GPU (XPU) — Linux

A working Flask server that runs [F5-TTS](https://github.com/SWivid/F5-TTS) on **Intel Arc GPUs** (A-series and B-series) using PyTorch's native XPU backend. No CUDA. No IPEX required separately.

Tested on **Intel Arc B580** (Battlemage) running **CachyOS (Arch Linux)**.

---

## The Problems This Solves

If you own an Intel Arc GPU and tried to run F5-TTS, you probably hit one or both of these:

### Problem 1 — `torchaudio.load` crashing with FFmpeg/TorchCodec error

Starting from `torchaudio >= 2.5`, the default audio backend switched to TorchCodec, which requires `libnvrtc.so` — a CUDA-only library. Intel Arc has no CUDA, so `torchaudio.load()` fails with an error like:

```
Could not load library libcudart.so.11.0
OSError: libnvrtc.so: cannot open shared object file
```

**Fix:** Monkey-patch `torchaudio.load` to use `soundfile` before importing f5-tts (see `f5tts_server.py`).

### Problem 2 — XPU not detected / IPEX version hell

Many tutorials tell you to install `intel_extension_for_pytorch` (IPEX) separately. Since **PyTorch 2.4+**, XPU support is built-in — `torch.xpu.is_available()` works natively without IPEX. Installing IPEX on top can cause version conflicts.

**Fix:** Use `torch==2.9.1+xpu` from PyTorch's own XPU index. No separate IPEX needed.

### Problem 3 — Docker doesn't work on Arch/CachyOS

Mounting Level Zero GPU libraries (`libze_intel_gpu.so`) from an Arch host into a Debian/Ubuntu container causes a segfault. The `.so` files are compiled against Arch's newer `libstdc++`, which is ABI-incompatible with the container's version.

**Fix:** Run on the host directly in a Python venv. The Dockerfiles in this repo work fine on Ubuntu/Fedora hosts where the container base image is closer to the host.

---

## Requirements

- Intel Arc GPU (A-series or B-series) with Level Zero drivers installed
- Python 3.10+
- Linux (tested on CachyOS/Arch; should work on Ubuntu, Fedora)

### Check that Level Zero is working

```bash
python3 -c "import torch; print(torch.xpu.is_available())"
# Should print: True
```

If it prints `False`, install the Intel GPU drivers:
- Arch/CachyOS: `sudo pacman -S intel-compute-runtime level-zero-loader`
- Ubuntu: follow [Intel's official guide](https://dgpu-docs.intel.com/driver/installation.html)

---

## Option A — Host venv (recommended for Arch/CachyOS)

```bash
# 1. Create venv
python3 -m venv venv_f5tts_xpu
source venv_f5tts_xpu/bin/activate

# 2. Install f5-tts with all deps first
pip install f5-tts flask soundfile

# 3. Force-reinstall torch XPU on top (overwrites the CPU torch that f5-tts pulled)
pip install torch==2.9.1+xpu torchaudio==2.9.1+xpu \
    --index-url https://download.pytorch.org/whl/xpu \
    --force-reinstall

# 4. Prepare reference audio directory
mkdir -p f5_data/refs
# Place your reference WAV files in f5_data/refs/
# See "Reference Audio" section below

# 5. Run
F5_DATA_DIR=$(pwd)/f5_data \
F5_DEVICE=xpu \
F5_PORT=5004 \
ZES_ENABLE_SYSMAN=1 \
SYCL_DEVICE_FILTER=level_zero:gpu \
ZE_AFFINITY_MASK=0 \
python3 f5tts_server.py
```

---

## Option B — Docker (Ubuntu/Fedora hosts)

### CPU fallback (any machine, no GPU required)

```bash
docker build -f Dockerfile.cpu -t f5tts-cpu .
docker run -p 5003:5003 \
    -v $(pwd)/f5_data:/app/data \
    f5tts-cpu
```

### XPU (Intel Arc — Ubuntu/Fedora hosts only)

```bash
docker build -f Dockerfile.xpu -t f5tts-xpu .
docker run -p 5004:5004 \
    --device /dev/dri \
    -v $(pwd)/f5_data:/app/data \
    f5tts-xpu
```

> **Arch/CachyOS users:** Docker XPU does not work due to ABI mismatch. Use Option A.

---

## API

The server exposes a single endpoint:

```
GET /tts?text=Hello world&voice=male_en&speed=1.0
```

| Parameter | Values | Default |
|-----------|--------|---------|
| `text` | Any string | — |
| `voice` | `male`, `female`, `male_en`, `female_en` | `female` |
| `speed` | Float (e.g. `0.9` for 10% slower) | `1.0` |

Returns: `audio/wav`

```bash
# Quick test
curl "http://localhost:5004/tts?text=Hello+world&voice=male_en" -o test.wav
aplay test.wav

# Health check
curl http://localhost:5004/health
```

---

## Reference Audio

F5-TTS is a voice-cloning TTS — it needs a short reference WAV (~5-10 seconds) to clone the voice from. Place your WAV files in `f5_data/refs/`:

```
f5_data/
└── refs/
    ├── male.wav        # PT-BR male voice reference
    ├── female.wav      # PT-BR female voice reference
    ├── male_en.wav     # EN male voice reference
    └── female_en.wav   # EN female voice reference
```

You can record your own voice or use any clean speech audio. If the reference files are missing, the server falls back to the built-in example bundled with f5-tts.

Edit the `VOICES` dict in `f5tts_server.py` to change voice names, paths, or the reference transcription text.

---

## Performance (Arc B580, 12GB VRAM)

| Metric | Value |
|--------|-------|
| First chunk (cold load) | ~6s |
| Subsequent generations | ~2s per 3-4s of audio |
| Generation ratio | ~0.5x realtime (2s to generate 4s audio) |

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `F5_DEVICE` | `xpu`, `cpu`, or `auto` (default: `auto`) |
| `F5_PORT` | Server port (default: `5003`) |
| `F5_DATA_DIR` | Path to data directory with `refs/` subfolder |
| `ZES_ENABLE_SYSMAN` | Set to `1` — enables Level Zero system management |
| `SYCL_DEVICE_FILTER` | Set to `level_zero:gpu` — targets the GPU via Level Zero |
| `ZE_AFFINITY_MASK` | Set to `0` — selects first GPU if multiple are present |

---

## Why not IPEX?

Intel Extension for PyTorch (IPEX) used to be required for Arc GPU acceleration. Since **PyTorch 2.4**, XPU support (`torch.xpu`) is part of the main PyTorch release. You no longer need to install IPEX separately — it adds version conflict risk for no benefit.

---

## License

MIT
