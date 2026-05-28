# Multimodal Affective Behaviour Recognition

Emotion recognition from speech and facial cues using frozen self-supervised encoders (**Wav2Vec 2.0** and **ViT**), comparing early, late, and cross-attention fusion, with a **layer-wise probing** analysis of *where* emotional information is encoded inside each encoder. Evaluated on **IEMOCAP** (audio, 4-class, speaker-independent) and **MELD** (audio + visual, 7-class).

The project deliberately keeps the backbones frozen and trains only lightweight heads. The aim is not to chase leaderboard numbers but to study how far frozen self-supervised representations carry affective signal, how that signal is distributed across layers, and how it behaves under different fusion strategies.

---

## Key findings

**1. Emotional information peaks in mid-network layers and decays at the top.**
On IEMOCAP, a linear probe on Wav2Vec 2.0 hidden states rises through the early and middle layers, peaks at **layer 7 (0.565 UA)**, then drops sharply at the final layer 12 (0.478). The last layer specialises for the ASR pre-training objective and discards paralinguistic detail, so probing the default final layer is suboptimal for emotion. This is the kind of representational signature that motivates layer-aware use of self-supervised models.

**2. The signal is dataset-dependent.**
MELD's layer-wise probe curves are flat and low for both modalities (audio peak 0.357 wF1 at layer 9; visual peak 0.343 wF1 at layer 9), in contrast to IEMOCAP's clean peak. Acted, segmented IEMOCAP speech carries a sharp per-utterance emotional signal; MELD's conversational TV clips do not, once text and dialogue context are removed.

**3. Fusion is bounded by the weaker modality.**
On MELD, every fusion strategy converges to roughly the same performance (~0.35–0.36 weighted F1) because the visual stream is weak. Cross-attention achieves the best **macro-F1**, i.e. the best balance across rare emotions, but no fusion strategy decisively beats audio alone. Notably, a naive *linear* concatenation of the two modalities underperforms the unimodal probes, while a *neural* early-fusion head recovers a small gain — fusion needs non-linearity to exploit a weak second modality rather than being distracted by it.

---

## Results

### IEMOCAP — 4-class (neutral, sad, angry, happy), speaker-independent

Session-independent split: train on Sessions 1–4, test on Session 5. Excited is merged into happy, following the standard IEMOCAP protocol. Best representation: Wav2Vec 2.0 layer 7, MLP head.

| Metric | Score |
|---|---|
| WA (weighted accuracy) | 0.605 |
| UA (unweighted accuracy / macro recall) | 0.624 |
| Weighted F1 | 0.608 |

### MELD — 7-class (neutral, joy, sadness, anger, surprise, fear, disgust)

Audio = Wav2Vec 2.0 layer 9, visual = ViT layer 10, frozen backbones, lightweight heads, softened (sqrt-inverse-frequency) class weighting.

| Model | Test acc | Weighted F1 | Macro F1 |
|---|---|---|---|
| Audio only | 0.385 | 0.359 | 0.181 |
| Visual only | 0.395 | 0.348 | 0.159 |
| Early fusion | **0.407** | **0.360** | 0.169 |
| Late fusion | 0.328 | 0.329 | 0.174 |
| Cross-attention (pooled) | 0.365 | 0.353 | 0.180 |
| Cross-attention (sequence-level) | 0.359 | 0.350 | **0.182** |

Majority-class baseline (always predict *neutral*): 0.481 accuracy / 0.313 weighted F1.

### Layer-wise probing peaks

| Probe | Peak layer | Score |
|---|---|---|
| IEMOCAP audio (UA) | 7 | 0.565 |
| MELD audio (weighted F1) | 9 | 0.357 |
| MELD visual (weighted F1) | 9 | 0.343 |

---

## Method

### Feature extraction
- **Audio** — Wav2Vec 2.0 (`facebook/wav2vec2-base-960h`). Audio resampled to 16 kHz mono, capped at 8 s. All 13 hidden-state layers retained. Two representations cached: a mean-pooled vector per layer (`[13, 768]`) for the per-utterance models and probes, and a frame-level sequence (`[T≤200, 768]`) at layer 9 for the sequence-level cross-attention model.
- **Visual** — ViT (`google/vit-base-patch16-224`). 4 frames sampled evenly per clip, faces detected with **MTCNN** (face boxes detected on a downscaled frame for speed, then cropped from the full-resolution frame; centre-crop fallback when no face is found). CLS tokens averaged across frames, all 13 layers retained (`[13, 768]`).
- Both backbones are **frozen**; only the classification/fusion heads are trained.

### Fusion models
- **Early** — concatenate audio and visual vectors, MLP classifier.
- **Late** — separate per-modality classifiers, combined with a learned scalar weight.
- **Cross-attention (pooled)** — audio and visual vectors projected to a shared space and allowed to attend to each other before classification.
- **Cross-attention (sequence-level)** — the visual vector queries the full sequence of audio frame embeddings via multi-head attention with padding masks, concatenated with a masked-mean audio pooling.

### Probing
For each of the 13 layers, a standardised L2-regularised logistic-regression probe is trained on the frozen features and evaluated on the held-out test set (UA for IEMOCAP, weighted F1 for MELD). This traces how linearly decodable emotion is at each depth.

---

## Repository contents

```
multimodal-affective-behaviour-recognition.ipynb   # end-to-end notebook
results/
  layerwise_probing.png        # IEMOCAP peak vs MELD flat curves
  confusion_matrices.png       # IEMOCAP 4-class + MELD early-fusion
  layer_curves.json            # raw per-layer probe scores
  meld_results.csv             # MELD model comparison table
checkpoints/                   # trained head weights (.pt)
```

---

## Reproducing

The notebook was developed on Kaggle (T4 GPU, 12-hour session). It expects the MELD raw videos mounted as a Kaggle input dataset and pulls IEMOCAP audio from the Hugging Face Hub (`AbstractTTS/IEMOCAP`).

1. Attach a MELD raw-video dataset (the notebook auto-detects the `MELD.Raw` folder layout).
2. Enable a GPU accelerator and internet access.
3. Run top to bottom. Extracted features are cached to `/kaggle/working/features`, so re-runs skip completed work.

Approximate runtimes on a single T4: audio feature extraction ~5–10 min, ViT feature extraction ~70 min, all head training and probing a few minutes each on cached features.

**Tech stack:** Python, PyTorch, Hugging Face Transformers, Wav2Vec 2.0, ViT, facenet-pytorch (MTCNN), OpenCV, Librosa, scikit-learn.

---

## Limitations

These are stated plainly because they frame what the numbers mean.

- **Frozen backbones cap absolute performance.** Fine-tuning Wav2Vec 2.0 / ViT would raise scores substantially; the design choice here is to isolate the quality of the pre-trained representations themselves.
- **MELD is text-dominant.** Published MELD systems reaching 60%+ weighted F1 rely on the text modality and surrounding conversational context. This project uses only audio and vision per isolated utterance, which is the harder, weaker-signal setting.
- **IEMOCAP is audio-only.** The IEMOCAP video stream requires the USC academic licence, so the facial modality and cross-modal fusion are demonstrated on MELD only; IEMOCAP results are audio + probing.
- **MELD visual features are face/scene crops** without active-speaker selection, so in multi-party frames the detected face is not guaranteed to be the speaker.

---

## Datasets

- **MELD** — Poria et al., *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations*, ACL 2019.
- **IEMOCAP** — Busso et al., *IEMOCAP: Interactive Emotional Dyadic Motion Capture Database*, Language Resources and Evaluation, 2008.
