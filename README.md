# Project Medical Wearables

A deep-learning project for **ECG reconstruction from PPG signals** with a preliminary **rule-based sleep monitoring** pipeline for wearable health applications.

## Overview

This project investigates whether physiologically meaningful ECG signals can be reconstructed from wearable PPG signals using deep learning. In addition to waveform reconstruction, the project also explores whether reconstructed ECG can support downstream analysis such as:

- heart rate (HR) extraction
- heart rate variability (HRV) analysis
- preliminary sleep/wake monitoring

The repository includes:

- a **baseline LSTM model**
- a **full reconstruction model** with temporal transformation and attention
- training and inference scripts
- a sleep-monitoring pipeline based on reconstructed ECG

## Repository Structure

```text
project_medical_wearable/
├── config/               # Training configuration files
├── doc/                  # Project report / figures / documents
├── example/              # Example inputs for inference
├── modules/              # Core implementation
│   ├── data.py           # Dataset loading
│   ├── loss.py           # Loss functions
│   ├── models.py         # Model definitions
│   ├── trainer.py        # Training pipeline
│   └── util.py           # Utility functions
├── weights/              # Model weights
├── best_sleep_model.pth  # Sleep-monitoring related model checkpoint
├── inference.py          # ECG reconstruction inference script
├── sleep_monitor.py      # Rule-based sleep monitoring from reconstructed ECG
├── train.py              # Model training entry point
├── requirements.txt      # Python dependencies
└── LICENSE               # MIT license
```
## Task Description

The main task is to reconstruct ECG from PPG as a supervised sequence-to-sequence problem.

### Input
- PPG signal segments

### Output
- reconstructed ECG waveform

### Downstream analysis
- R-peak detection
- HR / HRV extraction
- rule-based sleep probability estimation
- binary Sleep/Wake classification

## Requirements

Install dependencies with:
```bash
pip install -r requirements.txt
```
## Datasets

This project uses two public datasets for ECG reconstruction:

- UQVIT
- BIDMC

Both datasets provide paired PPG and ECG recordings, enabling supervised reconstruction learning.

## Models

### 1. Baseline Model

A baseline LSTM model is used to capture temporal dependencies between PPG and ECG signals.

### 2. Full Model

The full model is a transformed attentional reconstruction network that:

- learns latent temporal representations from PPG
- compensates for temporal misalignment between PPG and ECG
- emphasizes informative waveform regions, especially QRS complexes

## Preprocessing

A unified preprocessing pipeline is applied before training:

- resampling signals to a common sampling rate
- bandpass filtering to suppress noise
- Min–Max normalization to `[-1, 1]`
- sliding-window segmentation for supervised learning

## Training

Model training is performed through `train.py` with configurable settings from the `config/` directory.

Example:

```bash
python train.py --flagfile config/UQVIT.cfg
```

## Inference

To reconstruct ECG from a PPG input:

```bash
python inference.py
```

## Sleep Monitoring

The repository also includes a preliminary sleep-monitoring pipeline:

```bash
python sleep_monitor.py
```

This script performs:
	1.	ECG reconstruction from PPG
	2.	R-peak detection
	3.	HR / HRV extraction
	4.	rule-based sleep probability estimation
	5.	binary Sleep/Wake segmentation

## Example output

Typical outputs of this project include:
	•	qualitative waveform comparison:
	•	reference PPG
	•	reconstructed ECG
	•	ground truth ECG
	•	quantitative ECG feature comparison:
	•	Mean HR
	•	SDNN
	•	RMSSD
	•	smoothed sleep probability curves
	•	binary Sleep/Wake visualization



