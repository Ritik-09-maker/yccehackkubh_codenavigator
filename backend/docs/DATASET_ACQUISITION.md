# MED-04 Phase 1: ISL Dataset Acquisition & Preprocessing Guide

This document describes how to acquire, verify, and preprocess the public Indian Sign Language (ISL) datasets locally for MED-04.

> **Privacy & Storage Policy:** All dataset videos, extracted `.npz` landmark tensors, and split manifests are stored **locally only** under `backend/data/`. Never upload raw patient webcam footage or third-party datasets to Supabase.

---

## 1. Supported Public Datasets

### A. AI4Bharat INCLUDE & INCLUDE-50 (Isolated Sign Words)
- **Source Repository:** https://github.com/AI4Bharat/INCLUDE
- **Zenodo Archive:** https://zenodo.org/records/4010759
- **Hugging Face Mirror:** https://huggingface.co/datasets/ai4bharat/INCLUDE
- **License:** Dataset under **CC BY 4.0**; companion code under **MIT**.
- **Scope:**
  - **INCLUDE:** 263 word classes across 15 categories (4,287+ videos).
  - **INCLUDE-50:** 50 curated word classes for rapid prototyping and evaluation.
- **Target Local Directories:**
  - `backend/data/raw/include/`
  - `backend/data/raw/include_50/`

### B. ISL-CSLTR (Continuous Sign Language Sentences)
- **Source:** Mendeley Data — *ISL-CSLTR: Indian Sign Language Dataset for Continuous Sign Language Translation and Recognition* (Navajeevan Residential School for the Deaf & SASTRA Deemed University).
- **License:** **CC BY 4.0** (verify exact license file inside downloaded archive).
- **Scope:** 700 continuous annotated videos across 100 spoken sentences performed by 7 signers.
- **Target Local Directory:**
  - `backend/data/raw/isl_csltr/`

---

## 2. Step-by-Step Local Setup (Windows PowerShell)

1. Download the official archives manually from Zenodo (`4010759`) and Mendeley Data into:
   - `c:\Users\sanjo\Downloads\med04\backend\data\raw\include\`
   - `c:\Users\sanjo\Downloads\med04\backend\data\raw\include_50\`
   - `c:\Users\sanjo\Downloads\med04\backend\data\raw\isl_csltr\`

2. Plan INCLUDE-50 archives (fetches Hugging Face `include_50 == true` metadata + Zenodo `4010759` headers only; **does not** download video archives):
   ```powershell
   cd c:\Users\sanjo\Downloads\med04\backend
   .\.venv\Scripts\python.exe -m isl_pipeline.cli plan-include50
   ```

3. Download, verify SHA-256/MD5 checksums, safely extract `INCLUDE-50` videos into `backend/data/raw/include_50/`, and generate `annotations.json` (requires explicit `--confirm`):
   ```powershell
   .\.venv\Scripts\python.exe -m isl_pipeline.cli fetch-include50 --confirm
   ```

4. Inspect download receipts, partial `.part` files, and `INCLUDE-50` dataset completeness:
   ```powershell
   .\.venv\Scripts\python.exe -m isl_pipeline.cli inspect-downloads
   .\.venv\Scripts\python.exe -m isl_pipeline.cli inspect-manifest
   ```

5. Run MediaPipe Holistic preprocessing using the generated `annotations.json`:
   ```powershell
   .\.venv\Scripts\python.exe -m isl_pipeline.cli preprocess `
     --annotations data\raw\include_50\annotations.json `
     --output-dir data\processed
   ```

4. Generate signer-independent `train` / `validation` / `test` / `clinical_eval` splits:
   ```powershell
   .\.venv\Scripts\python.exe -m isl_pipeline.cli build-splits `
     --index data\processed\sequence_index.json `
     --output data\splits\signer_splits.json `
     --seed 42
   ```
