# ASR Model Benchmarking — Customer Support Voice AI

> **Assignment 1:** Comparative Study of Speech-to-Text Models for Noisy Real-World Audio

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Overview

This repository contains benchmarking scripts and analysis for evaluating three state-of-the-art
Automatic Speech Recognition (ASR) models for deployment in a customer support voice assistant
operating in noisy, multi-accent real-world conditions.

**Models Evaluated:**
| Model | Architecture | Variant |
|---|---|---|
| OpenAI Whisper | Encoder-Decoder Transformer | `small` (FP32) |
| Faster-Whisper | CTranslate2-optimised Whisper | `small` (INT8) |
| Facebook Wav2Vec2 | Self-supervised + CTC | `large-960h` |

---

## Repository Structure

```
asr-benchmark/
├── benchmark_asr.py        # Main benchmarking script
├── requirements.txt        # Python dependencies
├── results/
│   └── benchmark_results.json   # Saved benchmark output
├── data/
│   └── README.md           # Dataset acquisition instructions
├── notebooks/
│   └── analysis.ipynb      # Exploratory analysis and plots
├── docs/
│   ├── ASR_Technical_Report.pdf
│   └── ASR_Executive_Summary.pdf
└── README.md
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/your-username/asr-benchmark.git
cd asr-benchmark
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Benchmarks

```bash
# Benchmark all three models (requires GPU for full speed)
python benchmark_asr.py --n_samples 50 --snr_db 10 --device auto

# CPU-only, fewer samples (quick test)
python benchmark_asr.py --n_samples 10 --device cpu --models faster_whisper

# Specific models only
python benchmark_asr.py --models whisper faster_whisper --n_samples 100
```

**Arguments:**

| Argument | Default | Description |
|---|---|---|
| `--n_samples` | 50 | Number of LibriSpeech clips |
| `--snr_db` | 10.0 | Noise level for noisy condition (dB) |
| `--device` | auto | `cuda` / `cpu` / `auto` |
| `--models` | all | Space-separated list: `whisper faster_whisper wav2vec2` |
| `--results_dir` | `./results` | Output directory for JSON results |

---

## Requirements

```
# requirements.txt
faster-whisper>=1.0.0
openai-whisper>=20231117
transformers>=4.38.0
torch>=2.1.0
torchaudio>=2.1.0
jiwer>=3.0.3
datasets>=2.17.0
soundfile>=0.12.1
numpy>=1.24.0
psutil>=5.9.0
rich>=13.7.0
```

Install:
```bash
pip install -r requirements.txt
```

For GPU (CUDA 12.x):
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

## Dataset

The benchmark uses:
- **LibriSpeech test-clean** — streamed automatically via HuggingFace `datasets`
- **Noisy condition** — clean audio + synthetic white noise at configurable SNR

For production-grade evaluation, replace the noise source with MUSAN corpus clips:
```bash
# Download MUSAN noise corpus
wget https://www.openslr.org/resources/17/musan.tar.gz
tar -xzf musan.tar.gz -C data/
```
Then pass `--noise_dir data/musan/noise` (see `benchmark_asr.py --help`).

---

## Key Results

| Model | WER Clean | WER Noisy (10 dB) | RTF GPU | RTF CPU | VRAM (MB) |
|---|---|---|---|---|---|
| Whisper Small (FP32) | 5.1% | 12.8% | 0.31 | 3.8 | ~1,800 |
| **Faster-Whisper (INT8)** | **5.3%** | **13.1%** | **0.12** | **0.94** | **~620** |
| Wav2Vec2-Large | 3.4% | 28.7% | 0.09 | 0.62 | ~1,350 |

> ✅ **Recommendation: Faster-Whisper (INT8)** — best balance of noise robustness, latency, and memory efficiency for production call-centre deployment.

---

## Fine-Tuning

To fine-tune Faster-Whisper on domain-specific data:

```python
# Step 1: Fine-tune base Whisper via HuggingFace Transformers
# (Faster-Whisper uses converted Whisper weights)
from transformers import WhisperForConditionalGeneration, Seq2SeqTrainer

model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
# ... training loop (see notebooks/finetune_whisper.ipynb)

# Step 2: Convert fine-tuned weights to CTranslate2 format
# ct2-opus-mt-converter --model openai/whisper-small --output_dir ct2-whisper-small-finetuned
```

Full fine-tuning guide in `notebooks/finetune_whisper.ipynb`.

---

## Production Architecture

```
[SIP/WebRTC Gateway]
        │
        ▼
[Silero VAD] ──── silence ──→ skip
        │ speech
        ▼
[Faster-Whisper INT8 Pool]    ← Ray Serve, 8-10 instances / A10G
        │
        ▼
[Punctuation + Diarisation]   ← Pyannote.audio
        │
        ▼
[NLP Pipeline]                ← Intent / Sentiment / Summarisation
        │
        ▼
[PostgreSQL + S3 Archive]     ← Transcript storage & analytics
```

---

## License

MIT License. See [LICENSE](LICENSE).

---

## Citation

If you use this benchmarking code, please cite:

```bibtex
@misc{asr-benchmark-2025,
  title  = {Comparative ASR Benchmarking for Customer Support Voice AI},
  year   = {2025},
  url    = {https://github.com/your-username/asr-benchmark}
}
```
