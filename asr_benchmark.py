import os
import json
import time
import re
import subprocess
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
import numpy as np
import unicodedata
import soundfile as sf
import jiwer
import torch
from rapidfuzz import fuzz

# CONFIG
AUDIO_DIR   = Path("./recordings")
WAV_DIR     = Path("./recordings_wav")
RESULTS_DIR = Path("./results")
DEEPGRAM_API_KEY = os.environ.get("DEEPGRAM_API_KEY", "KEY_HERE")

# Ground truth in Devanagari 
# Matches what the models output and eliminates script mismatch entirely
# Written to match natural spoken form (no punctuation, no numbers as digits)
GROUND_TRUTH: dict[str, str] = {
    "01_koramangala":    "हाँ भैया मैं कोरामंगला में रहता हूँ सिक्स्थ ब्लॉक के पास",
    "02_indiranagar":    "मेरा घर इंदिरानगर में है हंड्रेड फीट रोड के बिल्कुल सामने",
    "03_jayanagar":      "मैं जयानगर से हूँ फोर्थ ब्लॉक एरिया",
    "04_rajajinagar":    "सर मैं राजाजीनगर में रहता हूँ वेस्ट ऑफ कॉर्ड रोड के पास",
    "05_whitefield":     "भैया मुझे व्हाइटफील्ड जाना है आईटीपीएल के पास ड्रॉप करो",
    "06_electronic_city":"मैं इलेक्ट्रॉनिक सिटी फेज वन में काम करता हूँ रोज वहाँ जाता हूँ",
    "07_marathahalli":   "यार मराठहल्ली ब्रिज के पास बहुत ट्रैफिक होता है ना",
    "08_hebbal":         "मेरा ऑफिस हेब्बल में है फ्लाईओवर के जस्ट बाद वाला बिल्डिंग",
    "09_silk_board":     "अरे यार सिल्क बोर्ड पे तो रोज जाम लगता है एक घंटे से ज्यादा लग जाता है",
    "10_bellandur":      "हाँ बेलंदूर लेक के पास एक सोसायटी है वहाँ शिफ्ट हो रहा हूँ मैं",
    "11_hsr_layout":     "मैं एचएसआर लेआउट में हूँ सेक्टर टू आप डायरेक्टली आ सकते हो",
    "12_btm_layout":     "बीटीएम लेआउट में एक अच्छा फ्लैट मिला है मुझे ग्राउंड फ्लोर है",
    "13_yelahanka":      "नया घर येलहंका में लिया है एयरपोर्ट के करीब है तो कन्वीनिएंट है",
    "14_banashankari":   "बनशंकरी टेंपल के पास रहते हैं हम थर्ड स्टेज",
    "15_kr_puram":       "केआर पुरम स्टेशन से वॉकेबल डिस्टेंस पे है मेरा घर",
    "16_peenya":         "पीनिया इंडस्ट्रियल एरिया में है पीनिया जंक्शन से सीधे जाओ",
    "17_yeshwanthpur":   "हाँ हाँ यशवंतपुर सर्कल के पास है जल्दी आओ यार",
    "18_majestic":       "मेजेस्टिक बस स्टैंड पे हूँ मैं अभी कब आओगे",
    "19_sarjapur":       "सर्जापुर रोड पे न्यू प्रोजेक्ट चल रहा है साइट विजिट पे हूँ",
    "20_bommanahalli":   "बोम्मनहल्ली में शिफ्ट हुआ हूँ रीसेंटली इलेक्ट्रॉनिक सिटी के रास्ते पे है",
}

# Locality name in Devanagari for entity hit check
LOCALITY_MAP: dict[str, str] = {
    "01_koramangala":    "कोरामंगला",
    "02_indiranagar":    "इंदिरानगर",
    "03_jayanagar":      "जयानगर",
    "04_rajajinagar":    "राजाजीनगर",
    "05_whitefield":     "व्हाइटफील्ड",
    "06_electronic_city":"इलेक्ट्रॉनिक सिटी",
    "07_marathahalli":   "मराठहल्ली",
    "08_hebbal":         "हेब्बल",
    "09_silk_board":     "सिल्क बोर्ड",
    "10_bellandur":      "बेलंदूर",
    "11_hsr_layout":     "एचएसआर",
    "12_btm_layout":     "बीटीएम",
    "13_yelahanka":      "येलहंका",
    "14_banashankari":   "बनशंकरी",
    "15_kr_puram":       "केआर पुरम",
    "16_peenya":         "पीनिया",
    "17_yeshwanthpur":   "यशवंतपुर",
    "18_majestic":       "मेजेस्टिक",
    "19_sarjapur":       "सर्जापुर",
    "20_bommanahalli":   "बोम्मनहल्ली",
}

# Also accept these romanised/abbreviated variants in entity hit check
# (some models output mixed script)
LOCALITY_ALIASES: dict[str, list[str]] = {
    "11_hsr_layout":  ["hsr", "एचएसआर", "h s r"],
    "12_btm_layout":  ["btm", "बीटीएम", "b t m"],
    "15_kr_puram":    ["kr puram", "केआर", "k r"],
    "06_electronic_city": ["electronic city", "इलेक्ट्रॉनिक सिटी", "इलेक्ट्रानिक"],
    "09_silk_board":  ["silk board", "सिल्क बोर्ड", "सिल्क"],
}

CONDITION_MAP: dict[str, str] = {
    "01_koramangala":    "quiet",
    "02_indiranagar":    "quiet",
    "03_jayanagar":      "quiet",
    "04_rajajinagar":    "quiet",
    "05_whitefield":     "noisy",
    "06_electronic_city":"noisy",
    "07_marathahalli":   "noisy",
    "08_hebbal":         "noisy",
    "09_silk_board":     "noisy",
    "10_bellandur":      "noisy",
    "11_hsr_layout":     "phone",
    "12_btm_layout":     "phone",
    "13_yelahanka":      "phone",
    "14_banashankari":   "phone",
    "15_kr_puram":       "phone",
    "16_peenya":         "rushed",
    "17_yeshwanthpur":   "rushed",
    "18_majestic":       "rushed",
    "19_sarjapur":       "rushed",
    "20_bommanahalli":   "rushed",
}


# DATA CLASSES
@dataclass
class ClipResult:
    clip_id: str
    condition: str
    locality: str
    ground_truth: str
    hypothesis: str
    wer: float
    cer: float
    entity_hit: bool
    match_tier: str       # "exact" | "token_fuzzy" | "partial_fuzzy" | "none"
    rtf: float
    latency_s: float
    model: str
    error: Optional[str] = None


# UTILS
def convert_m4a_to_wav(audio_dir: Path, wav_dir: Path) -> list[Path]:
    wav_dir.mkdir(parents=True, exist_ok=True)
    wav_files = []
    for m4a in sorted(audio_dir.glob("*.m4a")):
        out = wav_dir / (m4a.stem + ".wav")
        if not out.exists():
            subprocess.run([
                "ffmpeg", "-i", str(m4a),
                "-ar", "16000", "-ac", "1", "-f", "wav", str(out),
                "-loglevel", "error"
            ], check=True)
            print(f"  converted: {m4a.name} → {out.name}")
        wav_files.append(out)
    return sorted(wav_files)


def normalize_text(text: str) -> str:
    """Normalize preserving spaces, used for exact substring and token checks."""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_compact(text: str) -> str:
    """Normalize and collapse spaces, used for whole-string fuzzy comparison."""
    return normalize_text(text).replace(" ", "")


# Keep a simple normalize() alias for WER/CER computation (unchanged behaviour)
def normalize(text: str) -> str:
    return normalize_text(text)


def entity_hit_check(clip_id: str, hypothesis: str) -> tuple[bool, str]:
    """Three-tier fuzzy entity check. Returns (hit, match_tier) for logging.

    Tier 1 : exact substring match (spaced)
    Tier 2 : token-level fuzz.ratio  (single-word candidates only, catches typos)
    Tier 3 : partial_ratio on compact strings (catches word-split localities)
    """
    hyp_spaced  = normalize_text(hypothesis)
    hyp_compact = normalize_compact(hypothesis)

    candidates = [LOCALITY_MAP.get(clip_id, "")]
    candidates += LOCALITY_ALIASES.get(clip_id, [])

    for candidate in candidates:
        if not candidate:
            continue
        cand_spaced  = normalize_text(candidate)
        cand_compact = normalize_compact(candidate)

        # Skip candidates too short to fuzzy-match reliably
        if len(cand_compact) < 3:
            continue

        # Tier 1 : exact substring
        if cand_spaced in hyp_spaced:
            return True, "exact"

        # Tier 2 : token-level fuzzy (only for single-word candidates)
        if " " not in cand_spaced:
            for token in hyp_spaced.split():
                token_compact = token.replace(" ", "")
                if fuzz.ratio(cand_compact, token_compact) >= 85:
                    return True, "token_fuzzy"

        # Tier 3 : partial ratio on compact strings
        # Higher threshold for short names to avoid false positives
        threshold = 88 if len(cand_compact) <= 6 else 82
        if fuzz.partial_ratio(cand_compact, hyp_compact) >= threshold:
            return True, "partial_fuzzy"

    return False, "none"


def compute_metrics(reference: str, hypothesis: str, clip_id: str) -> dict:
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    wer = jiwer.wer(ref, hyp) if ref and hyp else 1.0
    cer = jiwer.cer(ref, hyp) if ref and hyp else 1.0
    entity_hit, match_tier = entity_hit_check(clip_id, hypothesis)
    return {"wer": round(wer, 4), "cer": round(cer, 4),
            "entity_hit": entity_hit, "match_tier": match_tier}


def audio_duration(wav_path: Path) -> float:
    data, sr = sf.read(str(wav_path))
    return len(data) / sr


# MODEL 1 : DEEPGRAM
def transcribe_deepgram(wav_path: Path) -> tuple[str, float, float]:
    from deepgram import DeepgramClient, PrerecordedOptions
    client = DeepgramClient(DEEPGRAM_API_KEY)
    options = PrerecordedOptions(
        model="nova-2",
        language="hi",
        smart_format=True,
        punctuate=False,
    )
    with open(wav_path, "rb") as f:
        audio_data = f.read()
    t0 = time.perf_counter()
    response = client.listen.prerecorded.v("1").transcribe_file(
        {"buffer": audio_data, "mimetype": "audio/wav"}, options
    )
    latency = time.perf_counter() - t0
    transcript = response["results"]["channels"][0]["alternatives"][0]["transcript"]
    duration = audio_duration(wav_path)
    rtf = latency / duration
    return transcript, latency, rtf


# MODEL 2 : WHISPER large-v3
_whisper_model = None

def load_whisper():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        print("Loading Whisper large-v3...")
        _whisper_model = whisper.load_model("large-v3", device="cuda")
    return _whisper_model


def transcribe_whisper(wav_path: Path) -> tuple[str, float, float]:
    model = load_whisper()
    duration = audio_duration(wav_path)
    t0 = time.perf_counter()
    result = model.transcribe(str(wav_path), language="hi", task="transcribe", fp16=True)
    latency = time.perf_counter() - t0
    transcript = result["text"].strip()
    rtf = latency / duration
    return transcript, latency, rtf


# MODEL 3 : Meta MMS (facebook/mms-1b-all, Hindi adapter)
_mms_model = None
_mms_processor = None

def load_mms():
    global _mms_model, _mms_processor
    if _mms_model is None:
        from transformers import Wav2Vec2ForCTC, AutoProcessor
        print("Loading facebook/mms-1b-all (Hindi adapter)...")
        _mms_processor = AutoProcessor.from_pretrained("facebook/mms-1b-all")
        _mms_model = Wav2Vec2ForCTC.from_pretrained(
            "facebook/mms-1b-all",
            target_lang="hin",
            ignore_mismatched_sizes=True,
        ).cuda()
        _mms_processor.tokenizer.set_target_lang("hin")
        _mms_model.load_adapter("hin")
        _mms_model.eval()
        # Warmup pass so first-clip timing isn't inflated by CUDA init
        dummy = torch.zeros(1, 16000).cuda()
        dummy_input = _mms_processor(
            dummy.cpu().numpy().flatten(), sampling_rate=16000, return_tensors="pt"
        )
        with torch.no_grad():
            _mms_model(dummy_input.input_values.cuda())
        torch.cuda.synchronize()
    return _mms_model, _mms_processor


def transcribe_mms(wav_path: Path) -> tuple[str, float, float]:
    import torchaudio
    model, processor = load_mms()
    duration = audio_duration(wav_path)

    # Start timer HERE, includes all preprocessing cost
    t0 = time.perf_counter()

    wav, sr = torchaudio.load(str(wav_path))
    wav = torch.mean(wav, dim=0)
    if sr != 16000:
        wav = torchaudio.transforms.Resample(sr, 16000)(wav.unsqueeze(0)).squeeze(0)

    inputs = processor(
        wav.numpy(), sampling_rate=16000, return_tensors="pt"
    )
    with torch.no_grad():
        logits = model(inputs.input_values.cuda()).logits
    torch.cuda.synchronize()   # wait for GPU to actually finish

    predicted_ids = torch.argmax(logits, dim=-1)
    transcript = processor.decode(predicted_ids[0])

    latency = time.perf_counter() - t0
    # End timer HERE

    rtf = latency / duration
    return transcript, latency, rtf


# RUNNER
MODELS = {
    "deepgram":         transcribe_deepgram,
    "whisper-large-v3": transcribe_whisper,
    "mms-1b-hindi":     transcribe_mms,
}


def run_benchmark(wav_files: list[Path]) -> list[ClipResult]:
    results = []
    for model_name, infer_fn in MODELS.items():
        print(f"\n{'='*60}\n  Running: {model_name}\n{'='*60}")
        for wav in wav_files:
            clip_id = wav.stem
            gt = GROUND_TRUTH.get(clip_id, "")
            locality = LOCALITY_MAP.get(clip_id, "")
            condition = CONDITION_MAP.get(clip_id, "unknown")
            if not gt:
                print(f"  [skip] no ground truth for {clip_id}")
                continue
            try:
                hypothesis, latency, rtf = infer_fn(wav)
                metrics = compute_metrics(gt, hypothesis, clip_id)
                r = ClipResult(
                    clip_id=clip_id, condition=condition, locality=locality,
                    ground_truth=gt, hypothesis=hypothesis,
                    wer=metrics["wer"], cer=metrics["cer"],
                    entity_hit=metrics["entity_hit"],
                    match_tier=metrics["match_tier"],
                    rtf=round(rtf, 4), latency_s=round(latency, 3),
                    model=model_name,
                )
                tier_label = f"[{r.match_tier}]" if r.entity_hit else ""
                print(f"  {clip_id:25s} WER={r.wer:.2f}  entity={'✓'+tier_label if r.entity_hit else '✗':12s}  RTF={r.rtf:.2f}x  lat={r.latency_s:.2f}s")
            except Exception as e:
                r = ClipResult(
                    clip_id=clip_id, condition=condition, locality=locality,
                    ground_truth=gt, hypothesis="", wer=1.0, cer=1.0,
                    entity_hit=False, match_tier="none", rtf=0.0, latency_s=0.0,
                    model=model_name, error=str(e),
                )
                print(f"  {clip_id:25s} ERROR: {e}")
            results.append(r)
    return results


# ANALYSIS
def summarize(results: list[ClipResult]):
    import pandas as pd
    df = pd.DataFrame([asdict(r) for r in results])
    df_ok = df[df["error"].isna()]

    print("\n\n" + "="*60)
    print("  SUMMARY")
    print("="*60)

    overall = (
        df_ok.groupby("model")
        .agg(WER=("wer","mean"), CER=("cer","mean"),
             Entity_Hit_Pct=("entity_hit","mean"),
             Avg_RTF=("rtf","mean"), Avg_Latency_s=("latency_s","mean"))
        .round(3)
    )
    print("\n[Overall]")
    print(overall.to_string())

    by_condition = (
        df_ok.groupby(["model","condition"])
        .agg(WER=("wer","mean"), Entity_Hit_Pct=("entity_hit","mean"))
        .round(3)
    )
    print("\n[By Condition]")
    print(by_condition.to_string())

    failures = df_ok[df_ok["entity_hit"] == False]
    print("\n[Entity Failures]")
    for _, row in failures.iterrows():
        print(f"  [{row['model']}] {row['clip_id']:25s} | {row['locality']}")
        print(f"    GT : {row['ground_truth']}")
        print(f"    HYP: {row['hypothesis']}\n")

    print("\n[Fuzzy match tier breakdown — hits only]")
    hits = df_ok[df_ok["entity_hit"] == True]
    tier_counts = hits.groupby(["model", "match_tier"]).size().unstack(fill_value=0)
    print(tier_counts.to_string())

    return df


def save_results(results, df):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "raw_results.json", "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2, ensure_ascii=False)
    df.to_csv(RESULTS_DIR / "results.csv", index=False)
    print(f"\nSaved to {RESULTS_DIR}/")


# MAIN
if __name__ == "__main__":
    print("Step 1: Converting .m4a → .wav")
    wav_files = convert_m4a_to_wav(AUDIO_DIR, WAV_DIR)
    print(f"  {len(wav_files)} files ready\n")

    print("Step 2: Running benchmarks")
    results = run_benchmark(wav_files)

    print("\nStep 3: Analysis")
    df = summarize(results)
    save_results(results, df)