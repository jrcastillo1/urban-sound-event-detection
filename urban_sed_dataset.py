import torch
import librosa
import os
import random
import re
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

FORCE_REBUILD_MANIFESTS = True

TARGET_SAMPLE_RATE = 32000
CLIP_DURATION = 10.0
TARGET_NUM_SAMPLES = int(TARGET_SAMPLE_RATE * CLIP_DURATION)

N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 320
WIN_LENGTH = 1024
FMIN = 50
FMAX = TARGET_SAMPLE_RATE // 2

SEGMENT_SECONDS = 1.0

BATCH_SIZE = 16
NUM_EPOCHS = 25
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 8
DROPOUT = 0.3

# URBAN-SED target classes
TARGET_CLASSES = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
]

CLASS_TO_IDX = {name: i for i, name in enumerate(TARGET_CLASSES)}
IDX_TO_CLASS = {i: name for name, i in CLASS_TO_IDX.items()}
NUM_CLASSES = len(TARGET_CLASSES)

FREQ_REDUCTION_FACTOR = 8
assert N_MELS % FREQ_REDUCTION_FACTOR == 0, "N_MELS must be divisible by 8."
FREQ_AFTER_CNN = N_MELS // FREQ_REDUCTION_FACTOR

EXPECTED_FRAMES = int(np.floor((TARGET_NUM_SAMPLES - WIN_LENGTH) / HOP_LENGTH)) + 1

NUM_WORKERS = min(4, os.cpu_count() or 1)
PIN_MEMORY = False

def normalize_label(label) -> str:
    label = str(label).strip().lower()
    label = re.sub(r"[^a-z0-9]+", "_", label)
    label = re.sub(r"_+", "_", label).strip("_")
    return label

def apply_waveform_augmentation(y: np.ndarray) -> np.ndarray:
    """
    Safe audio augmentation for a beginner project.
    The label timestamps remain unchanged.
    """
    if random.random() < 0.5:
        y = y + np.random.normal(0.0, 0.003, size=y.shape).astype(np.float32)

    if random.random() < 0.5:
        gain = np.random.uniform(0.8, 1.2)
        y = y * gain

    return np.clip(y, -1.0, 1.0).astype(np.float32)

def apply_waveform_augmentation(y):
    if np.random.rand() < 0.5:
        y = y + 0.005 * np.random.randn(len(y))  # noise
    if np.random.rand() < 0.5:
        y = librosa.effects.pitch_shift(y, sr=TARGET_SAMPLE_RATE, n_steps=2)
    return y

# ----------- STRONGER AUGMENTATION -----------
# def apply_waveform_augmentation(y):
#     if np.random.rand() < 0.5:
#         y = y + 0.005 * np.random.randn(len(y))  # noise
#     if np.random.rand() < 0.5:
#         y = librosa.effects.pitch_shift(y, sr=TARGET_SAMPLE_RATE, n_steps=2)
#     return y


def pad_or_trim_audio(y: np.ndarray, target_length: int = TARGET_NUM_SAMPLES) -> np.ndarray:
    if len(y) < target_length:
        y = librosa.util.fix_length(y, size=target_length)
    elif len(y) > target_length:
        y = y[:target_length]
    return y.astype(np.float32)

def compute_log_mel(y: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=TARGET_SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        center=False,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
    return mel_db.astype(np.float32)

def build_frame_targets(events, n_frames: int) -> np.ndarray:
    """
    Returns a [T, C] binary matrix for strong labels.
    """
    frame_starts = np.arange(n_frames) * (HOP_LENGTH / TARGET_SAMPLE_RATE)
    frame_ends = frame_starts + (WIN_LENGTH / TARGET_SAMPLE_RATE)

    targets = np.zeros((n_frames, NUM_CLASSES), dtype=np.float32)

    for ev in events:
        label = normalize_label(ev["label"])
        if label not in CLASS_TO_IDX:
            continue

        idx = CLASS_TO_IDX[label]
        onset = max(0.0, float(ev["onset"]))
        offset = min(CLIP_DURATION, float(ev["offset"]))

        active = (frame_starts < offset) & (frame_ends > onset)
        targets[active, idx] = 1.0

    return targets

class UrbanSEDDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, augment: bool = False, return_meta: bool = True):
        self.df = dataframe.reset_index(drop=True).copy()
        self.augment = augment
        self.return_meta = return_meta

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        y, _ = librosa.load(row["audio_path"], sr=TARGET_SAMPLE_RATE, mono=True)
        y = pad_or_trim_audio(y, TARGET_NUM_SAMPLES)

        if self.augment:
            y = apply_waveform_augmentation(y)

        mel = compute_log_mel(y)
        events = row["events"]
        frame_targets = build_frame_targets(events, mel.shape[1])

        x = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)   # [1, N_MELS, T]
        target = torch.tensor(frame_targets, dtype=torch.float32) # [T, C]

        if self.return_meta:
            return x, target, row["clip_id"]
        return x, target
    





# =========================
# 21. Optional extension: spectrogram augmentation
# =========================

def spec_augment(
    mel_db: np.ndarray,
    time_mask_param: int = 20,
    freq_mask_param: int = 8,
    num_time_masks: int = 2,
    num_freq_masks: int = 2,
):
    """
    SpecAugment-style masking on a log-mel spectrogram.
    """
    mel = mel_db.copy()
    n_mels, n_frames = mel.shape

    for _ in range(num_time_masks):
        t = random.randint(0, time_mask_param)
        if t <= 0 or t >= n_frames:
            continue
        t0 = random.randint(0, n_frames - t)
        mel[:, t0:t0 + t] = 0.0

    for _ in range(num_freq_masks):
        f = random.randint(0, freq_mask_param)
        if f <= 0 or f >= n_mels:
            continue
        f0 = random.randint(0, n_mels - f)
        mel[f0:f0 + f, :] = 0.0

    return mel.astype(np.float32)

class UrbanSEDAugmentedDataset(UrbanSEDDataset):
    def __getitem__(self, idx):
        x, target, clip_id = super().__getitem__(idx)
        mel = x.squeeze(0).numpy()
        mel = spec_augment(mel)
        x = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)
        return x, target, clip_id