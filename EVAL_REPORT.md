# MED-04 Evaluation Report (`EVAL_REPORT.md`)

**Date**: 2026-12-18  
**Hardware**: `13th Gen Intel(R) Core(TM) i5-13420H` (8 cores / 12 logical processors), `15.64 GiB` RAM, CPU-only pure-NumPy ST-GCN runtime (`backend/app/recognition/model_loader.py`).  
**Model**: AI4Bharat OpenHands ST-GCN (`include_stgcn`, `epoch=215-step=23543.ckpt`, 263 INCLUDE classes, Apache-2.0).

---

## 1. Held-Out Sign Accuracy & Keypoint Normalization Ablation

Evaluated on **12 held-out test clips** from `backend/data/raw/include_50/` across the 3 locally downloaded INCLUDE-50 classes (`1. loud`, `2. quiet`, `3. happy`, 4 held-out clips per class, up to 48 frames sampled at stride 2):

| Pipeline Configuration | Clips | Top-1 Accuracy | Top-3 Accuracy |
| :--- | :---: | :---: | :---: |
| **Shoulder-Centered & Scaled (`center_and_scale_normalize_27`)** | 12 | **58.33%** (7/12) | **91.67%** (11/12) |
| **Raw Unnormalized Keypoints (Ablation)** | 12 | **0.00%** (0/12) | **0.00%** (0/12) |

**Finding**: Shoulder-midpoint centering and inverse inter-shoulder scaling (`center_and_scale_normalize_27`) is essential for spatial invariance; unnormalized coordinates collapse completely on held-out clips.

---

## 2. Continuous SOV-to-Clinical-English Reconstruction (15 Clinical Phrases)

Evaluated `reconstruct_clinical_english()` (`backend/app/recognition/reconstruction.py`) across 15 representative clinical SOV gloss sequences (`requires_patient_confirmation = True` enforced on all outputs):

| # | Input ISL Gloss Sequence (SOV) | Reconstructed Clinical English Draft |
| :---: | :--- | :--- |
| 1 | `I`, `FEVER`, `HAVE` | `I have fever.` |
| 2 | `PAIN`, `NO` | `No pain.` |
| 3 | `I`, `HEADACHE`, `TODAY`, `MORNING` | `I have headache today morning.` |
| 4 | `CHEST`, `PAIN`, `SEVERE` | `Severe chest pain.` |
| 5 | `BREATHE`, `DIFFICULTY`, `NOW` | `Breathe difficulty now.` |
| 6 | `COUGH`, `NIGHT`, `OFTEN` | `Cough night often.` |
| 7 | `MEDICINE`, `TAKE`, `DAILY` | `Take medicine daily.` |
| 8 | `I`, `DIZZY`, `FEEL` | `I feel dizzy.` |
| 9 | `FEVER`, `HIGH`, `YESTERDAY` | `High fever yesterday.` |
| 10 | `STOMACH`, `PAIN`, `MILD` | `Mild stomach pain.` |
| 11 | `I`, `SLEEP`, `NO` | `I do not sleep.` |
| 12 | `WATER`, `DRINK`, `NEED` | `Drink water need.` |
| 13 | `DOCTOR`, `HELP`, `NEED` | `Help doctor need.` |
| 14 | `VOMITING`, `NO` | `No vomiting.` |
| 15 | `I`, `HAPPY`, `TODAY` | `I have happy today.` |

- **Gloss Preservation**: `0` fabricated clinical symptoms; 100% of `source_glosses` are preserved alongside the editable draft (`IslTranslationPanel.tsx`).

---

## 3. Inference & End-to-End Streaming Latency

- **ST-GCN Window Inference Latency (CPU, pure-NumPy)**:
  - **Mean**: `272.10 ms` per window
  - **P95**: `325.96 ms` per window
- **Architecture Budget**:
  - Sign-to-doctor path (`/ws/landmarks` + `run_stgcn_window_inference` + WebRTC signaling) operates well within the `< 1.5 s` target budget on CPU.
  - Doctor-to-patient return path (browser Web Speech API / `/ws/signaling/{consultation_id}` captions + `/api/speech/sign-sequence` SVG skeletal avatar) avoids heavy server-side video rendering.
  - *Note*: Two-machine live WAN WebRTC media RTT depends on network conditions and TURN server (`VITE_WEBRTC_ICE_SERVERS`) configuration and was not benchmarked over two physical machines in this local run.

---

## 4. Scope & Honest Limitations

1. **Dataset Scope**: Only 3 INCLUDE-50 classes (`loud`, `quiet`, `happy`) are currently extracted in `backend/data/raw/include_50/`; remaining INCLUDE-50 archives/classes and custom clinical signs require downloading/training before full 50-class or clinical-domain WER benchmarking.
2. **Isolated-Sign Sliding Window**: `include_stgcn` is an isolated-sign classifier adapted with `TemporalLandmarkBuffer` (`window_size=48`, `min_sequence_frames=12`, `stride=8`, `min_motion_energy=0.006`) and `ContinuousGlossDecoder` (`cooldown_ms=1800`).
3. **Sign Avatar Coverage**: `SignAvatarPanel.tsx` renders real 27-node skeletal frames from `backend/data/manifests/sign_lexicon_27.json` for validated signs and explicitly falls back to synchronized high-contrast captions for unsupported words.
