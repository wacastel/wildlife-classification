# Wildlife Computer Vision Pipeline: Two-Stage Detection & Zero-Shot Classification

This repository demonstrates an end-to-end machine learning pipeline for processing wilderness camera trap footage. It utilizes a two-stage computer vision architecture to identify and classify wildlife in challenging environments (e.g., nighttime infrared, motion blur, partial occlusion).

A key focus of this project is **robust data engineering**, specifically the ability to stream and process out-of-core metadata payloads (5.5GB+ JSON files) efficiently without exhausting system memory, bridging the gap between full-stack data orchestration and modern ML inference.

## Architecture Overview

1. **Stage 1 (Object Detection - MegaDetector):** Acts as a spatial filter. Instead of running computationally expensive classification on empty backgrounds, MegaDetector parses the raw frames, identifies the presence of an "Animal", and extracts precise bounding box coordinates.
2. **Stage 2 (Zero-Shot Classification - CLIP):** Acts as the species classifier. The cropped bounding boxes are fed into OpenAI's CLIP (Contrastive Language-Image Pretraining) model. By leveraging zero-shot vision-language capabilities, the pipeline classifies the specific species (e.g., Zebra, Lion, Cheetah) without requiring custom model fine-tuning.

## Prerequisites

Install the required Python packages before running the pipeline:

```bash
pip install requests pillow transformers torch ijson scikit-learn matplotlib seaborn
```

## Data Acquisition (LILA BC)

This pipeline leverages the premier open-source ecological dataset from **LILA BC** (Labeled Information Library of Alexandria: Biology and Conservation). You will need to download two specific metadata files into the root of this project:

1. **The Ground Truth Metadata:**
   * **File:** `SnapshotSerengeti_S1-11_v2.1.json` (approx. 5.5GB)
   * **Location:** Available on the main LILA BC Snapshot Serengeti dataset page.
   * **Purpose:** Contains the absolute ground-truth species labels mapped by biologists.

2. **The MegaDetector Inferences:**
   * **File:** `snapshot-serengeti-2025-03-22-v1000.0.0-redwood_detections.filtered.json`
   * **Location:** Available on the LILA BC "MegaDetector results for camera trap datasets" page.
   * **Purpose:** Contains the pre-computed bounding box coordinates for the Stage 1 crops.

## Usage Instructions

### Step 1: Extract and Crop (Stage 1)
Run the cropping script to download specific test images on the fly and crop them strictly to the animal using MegaDetector's normalized coordinates.

```bash
python cropper.py
```
*Output: A local directory named `stage1_crops/` containing the isolated animal images.*

### Step 2: Classify and Evaluate (Stage 2)
Run the main orchestrator script. This script utilizes a custom C-binding stream interceptor (`SanitizeStream`) to lazily parse the 5.5GB ground-truth JSON, bypassing Python's memory limits and sanitizing invalid data types on the fly. It then passes the cropped images through CLIP, matches them against the true labels, and generates standardized ML evaluation metrics.

```bash
python run_pipeline.py
```
*Output: A console classification report (Precision, Recall, F1-Score) and a generated `confusion_matrix_results.png` heatmap visualization.*

<img width="3000" height="2400" alt="confusion_matrix_results" src="https://github.com/user-attachments/assets/d4161df4-d965-434d-b686-bf36358ae085" />
