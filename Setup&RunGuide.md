# ASR Benchmark — Setup & Run Guide

## 1. Environment (on my college's H100 cluster)

```bash

sudo apt-get install -y ffmpeg

conda create -n asrbench python=3.10

pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

pip install "deepgram-sdk<4" openai-whisper jiwer soundfile pydub pandas transformers rapidfuzz

```

## 2. API Keys

```bash

export DEEPGRAM_API_KEY="deepgram key"

```

## 3. Run

```bash

python asr_benchmark.py

```

## 4. Output

- `results/raw_results.json` — full per-clip data
- `results/results.csv` — tabular
- Console prints: overall table, by-condition breakdown, entity failure log