# 🎧 Urban Sound Event Detection (SED) with Deep Learning - CRNN

## ❓ Main Question

How can we automatically detect **what sounds occur and when they occur** in complex, real-world urban audio environments where multiple sound events overlap?

---

## 🌍 Why This Matters

Urban environments are filled with rich and overlapping soundscapes. Being able to automatically detect and localize sound events has important applications in:

- 🏙️ Smart city monitoring (e.g., detecting sirens, gunshots)
- 🚨 Public safety and surveillance
- 🚗 Autonomous systems and environmental awareness
- 🏠 Smart home and assistive technologies

However, this is a **challenging problem** because:
- Multiple sounds can occur simultaneously (**polyphonic audio**)
- Sounds vary in duration and intensity
- Noise and background clutter are common

---

## 🛠️ How This Project Solves It

In this project, we build an end-to-end deep learning pipeline that:

1. Converts raw audio into **log-mel spectrograms** (time-frequency representations)
2. Transforms annotations into **frame-level labels**
3. Trains a **Convolutional Recurrent Neural Network (CRNN)**:
   - CNN layers learn spectral patterns
   - BiGRU layers learn temporal dependencies
4. Evaluates performance using:
   - Segment-based F1 scores
   - **Polyphonic Sound Detection Score (PSDS)**

---

## 🔑 Keywords

Sound Event Detection (SED), Polyphonic Audio, Deep Learning, CRNN, Log-Mel Spectrograms, Urban Audio, Time-Series Classification, Sequence Modeling, PSDS

---

## 📌 Project Overview

Sound Event Detection (SED) aims to **identify *what* sound events occur and *when* they occur** in an audio signal.

Unlike simple classification, this is a **multi-label, time-dependent problem**:
- Multiple sounds can occur at the same time (polyphonic)
- Each sound has a temporal extent (start → end)

In this project, we:
- Convert raw audio into **log-mel spectrograms**
- Train a **CRNN model (CNN + BiGRU)** to detect events over time
- Evaluate performance using **segment-based F1 scores** and **PSDS**

---

## 🌍 Motivation & Applications

SED plays a key role in real-world systems such as:

- 🏙️ **Smart cities** (e.g., detecting sirens, gunshots, traffic)
- 🔊 **Surveillance systems**
- 🚗 **Autonomous vehicles**
- 🏥 **Healthcare monitoring**
- 🏠 **Smart homes & IoT assistants**

This project specifically focuses on **urban environments**, making it highly relevant for public safety and city analytics.

---

## 📚 References

This project is based on:

- Mesaros et al. (2021) — *Sound Event Detection: A Tutorial*  
- Ciaburro & Puyana-Romero (2026) — *SED in Smart Cities: A Review*

Dataset:
- URBAN-SED dataset (synthetic urban sound mixtures generated with Scaper)

---

## 📂 Project Structure

.
├── notebook.ipynb  
├── data/  
│   ├── audio/  
│   │   ├── train/  
│   │   ├── validate/  
│   │   └── test/  
│   └── annotations/  
│       ├── train/  
│       ├── validate/  
│       └── test/  
├── outputs/  
│   ├── training_history.csv  
│   ├── final_metrics.json  
│   └── class_to_idx.json  
├── model_checkpoints/  
│   └── best_crnn_sed.pth  
├── urban_sed_dataset.py (optional modularization)  
└── README.md  

---

## 🔊 Dataset

The **URBAN-SED dataset** contains:
- `.wav` audio clips (10 seconds each)
- `.jams` annotations with event-level timestamps

Each clip contains:
- Background noise
- Multiple overlapping foreground events (e.g., siren, dog bark)

---

## ⚙️ Pipeline Overview

### 1. Data Processing
- Parse `.jams` files into structured event lists
- Build dataset manifests (CSV)
- Extract:
  - onset
  - offset
  - label

---

### 2. Feature Extraction

We convert audio into **log-mel spectrograms**:

- Time-frequency representation
- Matches human auditory perception
- Input to neural network

---

### 3. Frame-Level Target Creation

- Convert event timestamps → frame-level labels
- Output shape:
  [time_frames, num_classes]

---

### 4. Model: CRNN Architecture

The model combines:

#### 🔹 CNN (Feature Extraction)
- Learns spectral patterns (e.g., frequency signatures)

#### 🔹 RNN (Temporal Modeling)
- Bidirectional GRU captures time dependencies

#### 🔹 Output Layer
- Frame-wise multi-label predictions

---

## 🧠 Model Architecture Summary

Input: [Batch, 1, Mel, Time]

→ Conv2D + Pooling  
→ Conv2D + Pooling  
→ Conv2D + Pooling  

→ Reshape (flatten freq dimension)  

→ BiGRU (layer 1)  
→ BiGRU (layer 2)  

→ Fully Connected  

Output: [Batch, Time, Classes]

---

## 📊 Evaluation Metrics

### Segment-Based Metrics
- Precision
- Recall
- F1 Score (micro & macro)

### 🎯 PSDS (Polyphonic Sound Detection Score)
- Robust evaluation across thresholds
- Penalizes:
  - False positives
  - Temporal misalignment
- Standard metric in research benchmarks

---

## 🚀 Training Details

- Loss: **BCEWithLogitsLoss (with class weighting)**
- Optimizer: **AdamW**
- Scheduler: **Cosine Annealing**
- Early stopping based on validation F1
- Checkpointing best model

---

## 📈 Results

Typical observations:
- Training loss ↓ steadily
- Validation F1 plateaus (~0.52–0.53)
- Overfitting occurs after ~10–15 epochs

---

## ⚠️ Challenges & Limitations

- Class imbalance
- Limited augmentation
- Frame-level labeling noise
- Fixed spectrogram resolution

---

## 🔧 Extensions & Improvements

High-impact improvements you can try:

### 🔊 Data & Features
- Increase mel resolution (e.g., 120 mel bins)
- Use smaller hop length → better time resolution
- Apply SpecAugment

### 🧠 Model
- Add dropout
- Increase GRU layers
- Try attention mechanisms

### ⚖️ Training
- Dynamic class weighting
- Focal loss
- Stronger augmentation

### 📊 Evaluation
- PSDS tuning
- Event-based F1 (not just segment-based)

---

## ▶️ How to Run

1. Install dependencies:
pip install librosa torch pandas numpy tqdm scikit-learn psds_eval

2. Place dataset in:
data/audio/*  
data/annotations/*  

3. Run notebook:
jupyter notebook

4. Train model and evaluate

---

## 💡 Key Takeaways

- SED is fundamentally a **time-aware multi-label problem**
- CRNN is a strong baseline combining spatial + temporal modeling
- Evaluation is **non-trivial** → PSDS is critical
- Data representation (log-mel) is crucial for performance

---

## 👤 Author

Joshua Castillo  
AI Product Manager / Data Scientist  
