import os
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from tqdm import tqdm
import glob

# ================= 配置区域 =================
# 请确保路径完全正确
DATA_ROOT = r"D:\Master_Ulm\25ws\Project_Medical_Wearables\ppg2ecg-pytorch-master\data\walch-apple-watch"

# 输出目录
OUTPUT_DIR = os.path.join(DATA_ROOT, "processed_data")

# 参数设置
SAMPLING_RATE = 10  # 目标采样率 10Hz
EPOCH_SEC = 30  # 窗口长度 30秒
EPOCH_LEN = SAMPLING_RATE * EPOCH_SEC  # 300点


# ===========================================

def load_csv_data(filepath, column_names):
    """
    读取 CSV 文件 (专门针对带表头的 CSV)
    """
    try:
        # header=0 表示第一行是表头，我们需要跳过它，并使用我们自定义的 column_names
        # engine='python' 更稳定
        df = pd.read_csv(filepath, header=0, names=column_names, engine='python')

        # --- 数据清洗 (防御性编程) ---
        # 防止 CSV 里有空行或者非数字的脏数据
        # 强制转为数字，无法转换的变为 NaN
        for col in column_names:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # 删除任何包含空值的行
        df = df.dropna()

        return df
    except Exception as e:
        # 如果读取失败（比如文件是空的），返回 None
        # print(f"Error reading {filepath}: {e}")
        return None


def process_subject(subject_id):
    """处理单个受试者"""

    # 1. 构建 CSV 文件路径 (注意这里后缀全是 .csv)
    path_acc = os.path.join(DATA_ROOT, "motion", f"{subject_id}_acceleration.csv")
    path_hr = os.path.join(DATA_ROOT, "heart_rate", f"{subject_id}_heartrate.csv")
    path_lbl = os.path.join(DATA_ROOT, "labels", f"{subject_id}_labeled_sleep.csv")

    # 检查文件是否存在
    if not (os.path.exists(path_acc) and os.path.exists(path_hr) and os.path.exists(path_lbl)):
        return None, None, None

    # 2. 读取数据
    # Motion: timestamp, x, y, z
    df_acc = load_csv_data(path_acc, column_names=['time', 'x', 'y', 'z'])
    # HR: timestamp, bpm
    df_hr = load_csv_data(path_hr, column_names=['time', 'bpm'])
    # Label: timestamp, label
    df_lbl = load_csv_data(path_lbl, column_names=['time', 'label'])

    if df_acc is None or df_hr is None or df_lbl is None:
        return None, None, None

    # 3. 时间同步与插值
    t_start = df_lbl['time'].min()
    t_end = df_lbl['time'].max()

    # 创建 10Hz 的统一时间轴
    target_times = np.arange(t_start, t_end, 1 / SAMPLING_RATE)

    # --- A. 加速度计插值 ---
    # 去重：防止时间戳重复
    df_acc = df_acc.groupby('time').mean().reset_index()
    f_acc = interp1d(df_acc['time'], df_acc[['x', 'y', 'z']], axis=0, kind='linear', bounds_error=False, fill_value=0)
    acc_interp = f_acc(target_times)

    # --- B. 心率插值 ---
    df_hr = df_hr.groupby('time').mean().reset_index()
    # 心率使用 'previous' (保持前值) 插值更科学
    f_hr = interp1d(df_hr['time'], df_hr['bpm'], kind='previous', bounds_error=False, fill_value="extrapolate")
    hr_interp = f_hr(target_times).reshape(-1, 1)

    # --- C. 标签插值 ---
    f_lbl = interp1d(df_lbl['time'], df_lbl['label'], kind='nearest', bounds_error=False, fill_value="extrapolate")
    lbl_interp = f_lbl(target_times)

    # 4. 合并特征 [x, y, z, hr]
    features = np.concatenate([acc_interp, hr_interp], axis=1)

    # 5. 标准化 (Z-Score)
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0) + 1e-6
    features = (features - mean) / std

    # 6. 切片 (Windowing)
    X_list = []
    y_list = []

    num_epochs = len(features) // EPOCH_LEN

    for i in range(num_epochs):
        start_idx = i * EPOCH_LEN
        end_idx = start_idx + EPOCH_LEN

        window_feat = features[start_idx:end_idx, :]
        window_lbl = lbl_interp[start_idx:end_idx]

        # 取标签众数
        vals, counts = np.unique(window_lbl, return_counts=True)
        epoch_label = vals[np.argmax(counts)]

        X_list.append(window_feat)
        y_list.append(epoch_label)

    if len(X_list) == 0:
        return None, None, None

    return np.array(X_list), np.array(y_list), subject_id


def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # 修改：搜索 .csv 文件
    search_pattern = os.path.join(DATA_ROOT, "motion", "*_acceleration.csv")
    motion_files = glob.glob(search_pattern)

    # 提取 ID
    subject_ids = [os.path.basename(f).split('_')[0] for f in motion_files]
    subject_ids = sorted(list(set(subject_ids)))

    print(f"Found {len(subject_ids)} subjects (CSV). Start processing...")

    count = 0
    for subj_id in tqdm(subject_ids):
        X, y, sid = process_subject(subj_id)

        if X is not None:
            np.save(os.path.join(OUTPUT_DIR, f"{sid}_X.npy"), X.astype(np.float32))
            np.save(os.path.join(OUTPUT_DIR, f"{sid}_y.npy"), y.astype(np.int64))
            count += 1

    if count == 0:
        print("Error: No data processed. Please check if CSV files are empty or paths are wrong.")
    else:
        print(f"\nProcessing complete! {count} subjects saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()