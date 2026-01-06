from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, filtfilt

from modules.models import PPG2ECG


# =========================================================
# ECG preprocessing for reconstructed ECG (QRS emphasis)
# =========================================================
def preprocess_ecg_for_rpeak(ecg, fs=100):
    """
    Preprocess reconstructed ECG for robust R-peak detection
    """
    # QRS band: 5–15 Hz
    b, a = butter(3, [5 / (fs / 2), 15 / (fs / 2)], btype='band')
    ecg_f = filtfilt(b, a, ecg)

    # Robust normalization
    ecg_f = ecg_f / (np.std(ecg_f) + 1e-6)
    return ecg_f


# =========================================================
# Load trained PPG2ECG model
# =========================================================
def load_model(weight_path, device):
    model = PPG2ECG(
        input_size=200,
        use_stn=True,
        use_attention=True
    ).to(device)

    checkpoint = torch.load(weight_path, map_location=device)
    model.load_state_dict(checkpoint["net"])
    model.eval()
    return model


# =========================================================
# Sliding-window ECG reconstruction
# =========================================================
def reconstruct_long_ecg(model, ppg, device, window=200, step=100):
    ecg_segments = []
    idx = 0

    while idx + window <= len(ppg):
        seg = ppg[idx:idx + window]
        seg = torch.from_numpy(seg).float().unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(seg)["output"].cpu().numpy()[0, 0]

        # Use center part only (avoid boundary artifacts)
        ecg_segments.append(out[50:150])
        idx += step

    return np.concatenate(ecg_segments)


# =========================================================
# HR / HRV computation (sleep-aware constraints)
# =========================================================
def compute_hr_hrv(ecg, fs=100):
    ecg_f = preprocess_ecg_for_rpeak(ecg, fs)

    # Physiological RR limits (sleep)
    min_rr = int(0.6 * fs)   # max ~100 bpm
    max_rr = int(1.5 * fs)   # min ~40 bpm

    peaks, _ = find_peaks(
        ecg_f,
        distance=min_rr,
        prominence=0.6
    )

    # R-peak times
    r_times = peaks / fs          # length N

    # RR intervals
    rr = np.diff(r_times)         # length N-1

    # Remove abnormal RR
    valid = (rr > 0.6) & (rr < 1.5)
    rr = rr[valid]

    # IMPORTANT: align time axis to RR / HR
    r_times_rr = r_times[:-1][valid]

    hr = 60 / rr                  # length N-1 (after valid)

    hrv = {
        "mean_hr": np.mean(hr),
        "sdnn": np.std(rr),
        "rmssd": np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 1 else 0
    }

    return r_times_rr, hr, rr, hrv



# =========================================================
# HR trend (sleep-scale smoothing)
# =========================================================
def hr_trend(r_times, hr, win_sec=60):
    t_list, hr_list = [], []

    for i in range(len(r_times)):
        t0 = r_times[i]
        mask = (r_times >= t0) & (r_times < t0 + win_sec)

        if np.sum(mask) >= 3:
            t_list.append(t0)
            hr_list.append(np.mean(hr[mask]))

    return np.array(t_list), np.array(hr_list)


# =========================================================
# Rule-based Sleep / Wake probability
# =========================================================
def compute_sleep_probability(r_times, hr, rr, win_sec=30):
    t_prob = []
    p_sleep = []

    for i in range(len(r_times)):
        t0 = r_times[i]
        mask = (r_times >= t0) & (r_times < t0 + win_sec)

        if np.sum(mask) < 3:
            continue

        hr_win = hr[mask]
        rr_win = rr[mask]

        mean_hr = np.mean(hr_win)
        rmssd = np.sqrt(np.mean(np.diff(rr_win) ** 2)) if len(rr_win) > 1 else 0

        # Rule-based scores
        hr_score = np.clip((70 - mean_hr) / 20, 0, 1)
        hrv_score = np.clip(rmssd / 0.1, 0, 1)

        slope = np.polyfit(r_times[mask], hr_win, 1)[0]
        trend_score = np.clip(-slope / 2, 0, 1)

        p = 0.5 * hr_score + 0.3 * hrv_score + 0.2 * trend_score

        t_prob.append(t0)
        p_sleep.append(p)

    return np.array(t_prob), np.array(p_sleep)

def smooth_sleep_probability(p_sleep, win_size=7):
    """
    Smooth sleep probability using moving average
    win_size: number of points (~3–5 minutes recommended)
    """
    if len(p_sleep) < win_size:
        return p_sleep

    kernel = np.ones(win_size) / win_size
    p_smooth = np.convolve(p_sleep, kernel, mode="same")
    return p_smooth

def sleep_wake_classification(
    t_sleep,
    p_sleep,
    prob_thresh=0.5,
    min_duration_sec=300
):
    """
    Convert sleep probability to binary Sleep/Wake labels
    Sleep = 1, Wake = 0
    """
    labels = (p_sleep >= prob_thresh).astype(int)

    # Enforce minimum duration
    min_len = int(min_duration_sec / np.median(np.diff(t_sleep)))

    labels_clean = labels.copy()
    start = 0

    while start < len(labels):
        end = start
        while end < len(labels) and labels[end] == labels[start]:
            end += 1

        segment_len = end - start
        if segment_len < min_len:
            labels_clean[start:end] = 1 - labels[start]

        start = end

    return labels_clean

# =========================================================
# Main
# =========================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    weight_path = Path(
        "D:/Master_Ulm/25ws/Project_Medical_Wearables/ppg2ecg-pytorch-master/logs/UQVIT/model/model_best.pth"
    )
    ppg_path = Path(
        "D:/Master_Ulm/25ws/Project_Medical_Wearables/ppg2ecg-pytorch-master/example/PPG_sleep.npy"
    )

    # Load PPG
    ppg = np.load(ppg_path)

    # Model
    model = load_model(weight_path, device)

    # ECG reconstruction
    ecg_long = reconstruct_long_ecg(model, ppg, device)

    # HR / HRV
    r_times, hr, rr, hrv = compute_hr_hrv(ecg_long)
    print("HRV metrics:", hrv)

    # HR trend
    t_hr, hr_curve = hr_trend(r_times, hr)

    # Sleep probability
    # Sleep probability (raw)
    t_sleep, p_sleep_raw = compute_sleep_probability(r_times, hr, rr)

    # ===== ADD SMOOTHING HERE =====
    p_sleep = smooth_sleep_probability(p_sleep_raw, win_size=7)

    # Sleep / Wake classification (after smoothing)
    sleep_labels = sleep_wake_classification(t_sleep, p_sleep)

    # =====================================================
    # Visualization
    # =====================================================
    plt.figure(figsize=(10, 4))
    plt.plot(t_hr / 60, hr_curve)
    plt.xlabel("Time (min)")
    plt.ylabel("Heart Rate (bpm)")
    plt.title("Sleep-related HR Trend (from reconstructed ECG)")
    plt.grid()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(t_sleep / 60, p_sleep)
    plt.axhline(0.5, linestyle="--")
    plt.xlabel("Time (min)")
    plt.ylabel("Sleep Probability")
    plt.title("Rule-based Sleep / Wake Probability")
    plt.grid()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(t_sleep / 60, p_sleep, label="Sleep Probability")
    plt.fill_between(
        t_sleep / 60,
        0,
        1,
        where=sleep_labels == 1,
        alpha=0.3,
        label="Detected Sleep"
    )
    plt.axhline(0.5, linestyle="--", color="gray")
    plt.xlabel("Time (min)")
    plt.ylabel("Probability")
    plt.title("Sleep / Wake Detection")
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(t_sleep / 60, p_sleep_raw, alpha=0.4, label="Raw Probability")
    plt.plot(t_sleep / 60, p_sleep, linewidth=2, label="Smoothed Probability")
    plt.axhline(0.5, linestyle="--", color="gray")
    plt.xlabel("Time (min)")
    plt.ylabel("Sleep Probability")
    plt.title("Smoothed Sleep Probability")
    plt.legend()
    plt.grid()
    plt.show()

    print("Reconstructed ECG length:", len(ecg_long))
    print("Detected R-peaks:", len(r_times))
    print("Sleep probability points:", len(p_sleep))


if __name__ == "__main__":
    main()
