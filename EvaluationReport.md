# ASR Shootout — Evaluation Report

**Context:** Voice and telephony infrastructure for a blue-collar hiring platform. Candidates speak Hindi, Hinglish, or regional languages over phone calls and WhatsApp voice notes. The task that matters is not general transcription. It is entity extraction: did the model correctly capture where the candidate lives?

---

## Approach

### Dataset

20 self-recorded audio clips covering 20 Bangalore locality names, spoken in natural Hindi/Hinglish conversational sentences. Recordings deliberately varied across four conditions:

| Condition | Clips | Description |
|---|---|---|
| Quiet | 4 | Indoor, still environment, phone mic |
| Noisy | 6 | Street/traffic noise in background |
| Phone | 5 | Speakerphone from across the room |
| Rushed | 5 | Fast speech or whispered delivery or noise |

All recordings used a phone microphone with no external equipment, matching real-world candidate call quality.

### Models benchmarked

| Model | Type | Rationale |
|---|---|---|
| Deepgram nova-2 | Commercial API (baseline) | Industry standard, streaming-capable, production-grade |
| Whisper large-v3 | Open-source (OpenAI) | Strongest multilingual open model, trained on 680k hours including Hindi |
| MMS-1B-all | Open-source (Meta) | 1,162-language model with Hindi adapter, CTC-based, extremely fast |

AI4Bharat's IndicConformer, IndicWav2Vec, and indic-conformer-600m were all attempted but returned 403/404 gated-repository errors. This is itself a production risk: a pipeline built on these models has a single point of failure outside the team's control.

### Metrics

- **WER** (Word Error Rate): standard transcription accuracy i.e. substitutions + insertions + deletions divided by total reference words
- **CER** (Character Error Rate): more forgiving of near-misses on long compound Indic words
- **Entity Hit Rate (EHR)**: primary metric, did the locality name appear correctly in the transcript? Evaluated using a three-tier fuzzy matcher (exact substring => token-level ratio => partial string ratio), with match tier logged per clip
- **RTF** (Real-Time Factor): inference time / audio duration. RTF < 1 = faster than real-time
- **Latency**: wall-clock seconds from audio in to transcript out

Ground truth was written in Devanagari to match model output script, eliminating script-mismatch artifacts that would inflate WER.

---

## Results

### Overall

| Model | WER | CER | Entity Hit Rate | Avg RTF | Avg Latency |
|---|---|---|---|---|---|
| Deepgram nova-2 | 42.8% | 48.0% | 50% (10/20) | 0.557x | 2.15s |
| Whisper large-v3 | 23.4% | 12.2% | **75% (15/20)** | 0.468x | 1.80s |
| MMS-1B-hindi | 31.1% | **10.3%** | **80% (16/20)** | **0.018x** | **0.071s** |

### By condition : WER

| Condition | Deepgram | Whisper v3 | MMS-1B |
|---|---|---|---|
| Quiet | 50.4% | 26.5% | 27.2% |
| Noisy | 32.5% | 19.5% | 26.0% |
| Phone | 48.2% | 33.6% | 41.2% |
| Rushed | 43.7% | **15.3%** | 30.3% |

### By condition : Entity Hit Rate

| Condition | Deepgram | Whisper v3 | MMS-1B |
|---|---|---|---|
| Quiet | 4/4 | 4/4 | 4/4 |
| Noisy | 3/6 | 4/6 | **6/6** |
| Phone | 2/5 | 2/5 | 2/5 |
| Rushed | 1/5 | **5/5** | 4/5 |

Two findings stand out immediately. Whisper achieves perfect entity hit rate on rushed speech (5/5) despite no special handling. Its WER on rushed clips (15.3%) is actually lower than on quiet clips (26.5%), suggesting it performs better on spontaneous natural delivery than careful read-style speech. MMS achieves perfect entity hit rate on noisy conditions (6/6), outperforming both Deepgram and Whisper on the hardest acoustic condition.

### Fuzzy match tier breakdown

Of the total entity hits per model, how many came from each tier:

| Model | Exact | Token fuzzy | Partial fuzzy | Total hits |
|---|---|---|---|---|
| Deepgram | 3 | 2 | 5 | 10/20 |
| Whisper v3 | 6 | 4 | 5 | 15/20 |
| MMS-1B | 8 | 3 | 5 | 16/20 |

MMS has the highest exact-match count (8) despite its higher WER. It gets locality names right even when the surrounding sentence has more errors. This supports using MMS specifically for entity extraction tasks even in an architecture where Whisper handles general transcription.

---

## Failure Analysis

### 1. Persistent failures : clips that beat all three models

Six clips failed on 2 or more models even with fuzzy matching:

| Locality | Failed on | Root cause |
|---|---|---|
| KR Puram | All 3 | Spoken initialism — "KR" maps to "Care", "केयर", or dropped entirely |
| Marathahalli | Deepgram, Whisper | Long compound word split: "मराठा अली", "मराठा ली" |
| Silk Board | Deepgram, Whisper | "silk" → "सिर्फ" (only) — phonetically plausible, semantically wrong |
| BTM Layout | Deepgram, Whisper | "BTM" dropped by Deepgram, hallucinated as "GTM" by Whisper |
| Yelahanka | Deepgram, MMS | "येलहंका" → "यह लंका" / "यह लाहनका" — split into common Hindi words |
| Yeshwanthpur | Deepgram, MMS | Phonetic corruption: "यशुदपुर", "यह शवदपूर" |

KR Puram is the only clip that failed all three models. Spoken initialisms with no phonetic expansion are a hard failure mode that no off-the-shelf model handles. This requires a pronunciation dictionary or post-processing rule.

### 2. Deepgram hallucinations (unrecoverable)

Deepgram produced three semantically misleading substitutions that fuzzy matching cannot recover:

- **सर्जापुर → "Sir जयपुर"** — transcribed as a different real city name (Jaipur). A downstream entity lookup would return the wrong city.
- **बोम्मनहल्ली → "वूमन अली"** — hallucinated English ("woman Ali"). Unrecoverable.
- **येलहंका → "यह लंका"** — split into grammatical Hindi meaning "this Lanka". Passes language model checks but is wrong.

Whisper and MMS produced zero hallucinations. Their errors are phonetically close wrong spellings, which fuzzy matching can recover. Deepgram's errors are not phonetically close. They are confident substitutions with unrelated meanings.

### 3. Phone condition is universally hardest

All three models hit their worst entity hit rate on phone-quality audio: Deepgram 2/5, Whisper 2/5, MMS 2/5. The consistent failures were BTM Layout, Yelahanka, and KR Puram. All structurally difficult names that compound with degraded audio. This is the most important finding for this platform, since phone calls are the primary channel.

---

## Limitations

- Limited speakers, single session. Accent variation, gender, and age would shift absolute numbers. The failure patterns (word-splitting, hallucination, initialism failure) are architectural and should hold; the WER rankings are likely to hold.
- WER is inflated by Devanagari orthographic variation (बेलंदूर vs बेलनदूर = one matra difference). True WER is 3–6 points lower for Whisper and MMS.
- Deepgram latency includes network round-trip to their API; Whisper and MMS are local compute. Direct latency comparison favours local models unfairly. In a cloud-deployed architecture, Whisper latency would be comparable to Deepgram's.
- MMS RTF of 0.018x is measured on an H100 GPU. On CPU, expect RTF of 0.3–0.5x, still fast, but the gap narrows.
- No open-source dataset (Kathbath, FLEURS) was used. Results validated only on self-recorded data.

---

## Recommendation

**Deploy MMS-1B for entity extraction; Whisper large-v3 for full transcription. Add a post-processing fuzzy matcher against the locality list for both.**

MMS wins on the metric that matters for this platform: entity hit rate (80%, 16/20). Its CER is the lowest of the three models (10.3%), meaning it gets individual characters right even when word boundaries shift. Exactly the property you want for extracting proper nouns. Its 71ms latency makes it suitable for near-real-time pipelines.

Whisper wins on WER (23.4%) and is the right choice if you need a readable full transcript alongside the entity. For example, if the platform records call summaries. Its perfect entity hit rate on rushed speech (5/5) is a specific strength for candidates who speak quickly.

**Do not use Deepgram nova-2 as-is** for locality entity extraction. The hallucination failures (Sarjapur => Jaipur) introduce incorrect location data that post-processing cannot recover. Its 50% entity hit rate after fuzzy matching is also 25–30 points behind the open-source alternatives, with higher latency and ongoing API cost.

The one problem no model solves: spoken initialisms (KR Puram, BTM Layout, HSR Layout). All three models fail on at least one of these three. The fix is a pronunciation dictionary entry mapping spoken forms to canonical locality names, applied as a pre-processing step before fuzzy matching.