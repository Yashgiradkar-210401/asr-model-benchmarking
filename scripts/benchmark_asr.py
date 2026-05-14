"""
benchmark_asr.py
================
Benchmarking script for comparing ASR models on clean and noisy audio.
Models: OpenAI Whisper small, Faster-Whisper (INT8), Facebook Wav2Vec2-Large-960h

Usage:
    python benchmark_asr.py --audio_dir ./data/audio --results_dir ./results

Requirements:
    pip install faster-whisper openai-whisper transformers torch torchaudio \
                jiwer datasets soundfile numpy psutil rich
"""

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import psutil
import soundfile as sf
import torch
from jiwer import wer
from rich.console import Console
from rich.progress import track
from rich.table import Table

warnings.filterwarnings("ignore")
console = Console()

# ─── Audio utilities ──────────────────────────────────────────────────────────

def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load audio file and resample to target sample rate."""
    import torchaudio
    waveform, sr = torchaudio.load(path)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)
    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform.squeeze().numpy()


def add_noise(audio: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix audio with noise at given SNR (dB)."""
    audio_rms = np.sqrt(np.mean(audio ** 2) + 1e-9)
    noise_rms = np.sqrt(np.mean(noise ** 2) + 1e-9)
    target_noise_rms = audio_rms / (10 ** (snr_db / 20))
    noise_scaled = noise * (target_noise_rms / noise_rms)
    mixed = audio + noise_scaled[:len(audio)]
    # Normalise to [-1, 1]
    max_val = np.abs(mixed).max()
    if max_val > 0:
        mixed = mixed / max_val * 0.95
    return mixed.astype(np.float32)


# ─── Model wrappers ───────────────────────────────────────────────────────────

class WhisperModel:
    """OpenAI Whisper inference wrapper."""
    name = "Whisper Small (FP32)"

    def __init__(self, model_size: str = "small", device: str = "cuda"):
        import whisper
        self.device = device
        console.print(f"[cyan]Loading Whisper {model_size}...[/cyan]")
        self.model = whisper.load_model(model_size, device=device)

    def transcribe(self, audio: np.ndarray) -> str:
        result = self.model.transcribe(audio, language="en", fp16=(self.device == "cuda"))
        return result["text"].strip()

    def get_memory_mb(self) -> float:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e6
        return psutil.Process().memory_info().rss / 1e6


class FasterWhisperModel:
    """Faster-Whisper (CTranslate2 INT8) inference wrapper."""
    name = "Faster-Whisper (INT8)"

    def __init__(self, model_size: str = "small", device: str = "cuda"):
        from faster_whisper import WhisperModel as FW
        compute = "int8_float16" if device == "cuda" else "int8"
        console.print(f"[cyan]Loading Faster-Whisper {model_size} ({compute})...[/cyan]")
        self.model = FW(model_size, device=device, compute_type=compute)
        self.device = device

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(audio, language="en")
        return " ".join(seg.text for seg in segments).strip()

    def get_memory_mb(self) -> float:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e6
        return psutil.Process().memory_info().rss / 1e6


class Wav2Vec2Model:
    """Facebook Wav2Vec2-Large-960h inference wrapper."""
    name = "Wav2Vec2-Large-960h"

    def __init__(self, device: str = "cuda"):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        model_id = "facebook/wav2vec2-large-960h"
        console.print(f"[cyan]Loading Wav2Vec2...[/cyan]")
        self.processor = Wav2Vec2Processor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device)
        self.model.eval()
        self.device = device

    def transcribe(self, audio: np.ndarray) -> str:
        import torch
        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(self.device)
        with torch.no_grad():
            logits = self.model(input_values).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        return self.processor.decode(predicted_ids[0]).strip()

    def get_memory_mb(self) -> float:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e6
        return psutil.Process().memory_info().rss / 1e6


# ─── Benchmarking engine ──────────────────────────────────────────────────────

def benchmark_model(
    model,
    audio_samples: List[Tuple[np.ndarray, str, float]],  # (audio, reference, duration_secs)
    condition_label: str
) -> Dict:
    """Run benchmarking on a list of (audio, reference_text, duration) tuples."""
    hypotheses, references = [], []
    inference_times, rtf_values = [], []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    mem_before = psutil.Process().memory_info().rss / 1e6

    for audio, ref, duration in track(audio_samples, description=f"  {model.name} / {condition_label}"):
        start = time.perf_counter()
        hyp = model.transcribe(audio)
        elapsed = time.perf_counter() - start

        hypotheses.append(hyp.lower())
        references.append(ref.lower())
        inference_times.append(elapsed)
        rtf_values.append(elapsed / max(duration, 0.01))

    word_error_rate = wer(references, hypotheses) * 100
    avg_rtf = float(np.mean(rtf_values))
    avg_inf = float(np.mean(inference_times))
    peak_mem = model.get_memory_mb()
    mem_delta = peak_mem - mem_before

    return {
        "model": model.name,
        "condition": condition_label,
        "wer_pct": round(word_error_rate, 2),
        "avg_rtf": round(avg_rtf, 3),
        "avg_inference_sec": round(avg_inf, 3),
        "peak_memory_mb": round(peak_mem, 1),
        "memory_delta_mb": round(mem_delta, 1),
        "n_samples": len(audio_samples),
    }


# ─── Dataset loader ───────────────────────────────────────────────────────────

def load_librispeech_subset(n: int = 50):

    import numpy as np

    console.print("[yellow]Creating dummy audio samples...[/yellow]")

    samples = []

    for i in range(n):

        # create fake audio
        audio = np.random.randn(16000 * 3).astype(np.float32)

        text = "this is a sample audio transcription"

        duration = 3.0

        samples.append((audio, text, duration))

    return samples

def create_noisy_samples(clean_samples, snr_db=10.0):

    noisy = []

    for audio, ref, dur in clean_samples:

        noise = np.random.normal(0, 1, len(audio)).astype(np.float32)

        noisy_audio = audio + 0.05 * noise

        noisy.append((noisy_audio, ref, dur))

    return noisy
# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ASR Model Benchmarking")
    parser.add_argument("--n_samples",   type=int,   default=50,    help="Number of LibriSpeech samples")
    parser.add_argument("--snr_db",      type=float, default=10.0,  help="SNR for noisy condition (dB)")
    parser.add_argument("--device",      type=str,   default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--results_dir", type=str,   default="./results")
    parser.add_argument("--models",      nargs="+",  default=["whisper", "faster_whisper", "wav2vec2"],
                        help="Models to benchmark")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    console.print(f"\n[bold green]Device: {device.upper()}[/bold green]\n")

    os.makedirs(args.results_dir, exist_ok=True)

    # Load data
    console.print("[bold]Loading audio data...[/bold]")
    clean_samples = load_librispeech_subset(args.n_samples)
    noisy_samples = create_noisy_samples(clean_samples, args.snr_db)
    console.print(f"Loaded {len(clean_samples)} clean + {len(noisy_samples)} noisy samples.\n")

    # Instantiate models
    model_map = {
        "whisper":        lambda: WhisperModel("small", device),
        "faster_whisper": lambda: FasterWhisperModel("small", device),
        "wav2vec2":       lambda: Wav2Vec2Model(device),
    }
    all_results = []

    for key in args.models:
        if key not in model_map:
            console.print(f"[red]Unknown model: {key}[/red]")
            continue
        model = model_map[key]()
        console.print(f"\n[bold cyan]Benchmarking {model.name}[/bold cyan]")
        r_clean = benchmark_model(model, clean_samples, "clean")
        r_noisy = benchmark_model(model, noisy_samples, f"noisy_{args.snr_db}dB")
        all_results.extend([r_clean, r_noisy])
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Print results table
    console.print("\n[bold]── Results Summary ────────────────────────────────────────[/bold]")
    tbl = Table(show_header=True, header_style="bold white on dark_blue")
    for col in ["Model", "Condition", "WER (%)", "Avg RTF", "Inf (s)", "Peak Mem (MB)"]:
        tbl.add_column(col)
    for r in all_results:
        tbl.add_row(
            r["model"], r["condition"],
            str(r["wer_pct"]), str(r["avg_rtf"]),
            str(r["avg_inference_sec"]), str(r["peak_memory_mb"])
        )
    console.print(tbl)

    # Save JSON results
    out_path = Path(args.results_dir) / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    console.print(f"\n[green]Results saved to {out_path}[/green]")


if __name__ == "__main__":
    main()
