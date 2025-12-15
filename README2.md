第二阶段：数据清洗与适配 (最关键的一步)
这里有一个巨大的技术挑战需要解决：

你的旧模型输入: input_size=200 (假设是 100Hz，即 2秒数据)。

睡眠分期标准: 30秒 (Epoch)。

MESA PPG: 采样率通常是 256Hz。

解决方案：切片策略 (Chunking Strategy) 我们不能把 30秒的数据直接塞进一个只能吃 2秒数据的模型里。 策略：我们将 30秒的 PPG 切成 15 个 2秒的小片段，分别喂给你的旧模型，提取出 15 个特征向量，然后把它们融合（比如取平均或拼接）。

完整预处理代码 (preprocess_mesa.py)
你需要安装 mne 库：pip install mne

Python

import os
import numpy as np
import mne
import pandas as pd
from scipy.signal import resample
from tqdm import tqdm

# ================= 配置 =================
# MESA 数据路径
DATA_ROOT = r"D:\Datasets\MESA" # 修改为你下载的路径
EDF_DIR = os.path.join(DATA_ROOT, "edfs")
XML_DIR = os.path.join(DATA_ROOT, "annotations")
OUTPUT_DIR = os.path.join(DATA_ROOT, "processed_mesa_for_transfer")

# 你的旧模型参数
OLD_MODEL_INPUT_SIZE = 200 # 200个点
OLD_MODEL_SR = 100         # 假设你旧模型是100Hz训练的 (200点=2秒)

# 睡眠分期参数
SLEEP_EPOCH_SEC = 30
TARGET_SR = 100 # 重采样到 100Hz 以匹配旧模型
POINTS_PER_EPOCH = SLEEP_EPOCH_SEC * TARGET_SR # 30 * 100 = 3000点
# =======================================

def read_mesa_subject(edf_path, xml_path):
    # 1. 读取 EDF
    # MESA 的 PPG 通道通常叫 'Pleth' 或 'Plethysmogram'
    # MESA 的 Actigraphy 通道通常叫 'Activity' (如果存在)
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    
    # 寻找 PPG 通道
    ppg_ch = [ch for ch in raw.ch_names if 'Pleth' in ch]
    if not ppg_ch:
        print(f"Skipping {edf_path}: No PPG channel found.")
        return None, None
    
    # 2. 读取标签 (Annotations)
    annot = mne.read_annotations(xml_path)
    raw.set_annotations(annot)
    
    # 3. 提取事件并对齐
    # MESA 标签通常是: "Sleep stage W", "Sleep stage 1", ...
    events, event_id = mne.events_from_annotations(
        raw, 
        event_id={'Sleep stage W': 0, 'Sleep stage 1': 1, 'Sleep stage 2': 2, 
                  'Sleep stage 3': 3, 'Sleep stage 4': 3, 'Sleep stage R': 4},
        chunk_duration=SLEEP_EPOCH_SEC,
        verbose=False
    )
    
    # 4. 提取数据 Epochs
    tmin = 0
    tmax = SLEEP_EPOCH_SEC - 1/raw.info['sfreq']
    
    epochs = mne.Epochs(
        raw, events, event_id, tmin, tmax, 
        picks=ppg_ch, baseline=None, preload=True, verbose=False
    )
    
    # 5. 重采样 (Resample) 到 100Hz
    # 原始可能是 256Hz，必须变成 100Hz 才能适应你的旧模型
    epochs.resample(TARGET_SR)
    
    # 获取数据 numpy array
    # X shape: [N_epochs, 1, 3000]
    X = epochs.get_data() 
    y = epochs.events[:, 2] # 标签列
    
    # 6. 标准化 (Z-Score)
    # 对每段 PPG 做归一化，非常重要！
    means = np.mean(X, axis=2, keepdims=True)
    stds = np.std(X, axis=2, keepdims=True) + 1e-6
    X = (X - means) / stds
    
    return X.astype(np.float32), y.astype(np.longlong)

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # 获取文件列表
    # MESA 文件名通常是 mesa-sleep-0001.edf
    edf_files = sorted([f for f in os.listdir(EDF_DIR) if f.endswith('.edf')])
    
    print(f"Found {len(edf_files)} files.")
    
    for edf_file in tqdm(edf_files):
        subj_id = edf_file.split('.')[0] # mesa-sleep-0001
        xml_file = f"{subj_id}-nsrr.xml" # 对应的标签文件
        
        edf_path = os.path.join(EDF_DIR, edf_file)
        xml_path = os.path.join(XML_DIR, xml_file)
        
        if not os.path.exists(xml_path):
            continue
            
        X, y = read_mesa_subject(edf_path, xml_path)
        
        if X is not None and len(X) > 0:
            # 保存
            np.save(os.path.join(OUTPUT_DIR, f"{subj_id}_ppg.npy"), X)
            np.save(os.path.join(OUTPUT_DIR, f"{subj_id}_labels.npy"), y)

if __name__ == "__main__":
    main()
第三阶段：构建迁移学习模型 (FusionNet)
现在，我们要构建那个能够加载你旧权重的模型。 你需要创建一个新文件 modules/transfer_model.py。

核心逻辑：

输入一个 [Batch, 1, 3000] 的 PPG (30秒)。

把它切成 15 个 [Batch, 1, 200] 的片段。

把这 15 个片段扔进你的 model_best.pth (Encoder部分)。

得到 15 个特征向量，将它们融合。

输出睡眠阶段。

Python

import torch
import torch.nn as nn
from modules.models import Generator  # 必须是你定义旧模型的文件

class TransferSleepNet(nn.Module):
    def __init__(self, FLAGS, pretrained_path):
        super(TransferSleepNet, self).__init__()
        
        # 1. 加载旧模型 (特征提取器)
        self.ppg_encoder = Generator(FLAGS)
        
        # 加载权重
        print(f"Loading weights from {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        # 适配权重字典 key (处理可能的 'module.' 前缀或不匹配)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        self.ppg_encoder.load_state_dict(state_dict, strict=False)
        
        # 冻结参数 (保护你的预训练成果)
        for param in self.ppg_encoder.parameters():
            param.requires_grad = False
            
        # 假设旧模型输出维度。如果不知道，可以在 forward 里 print 一下 feat.shape 看看
        # 假设 input=200 时，encoder 输出是 [Batch, 128, 1]
        self.feature_dim = 128 # 需确认！
        
        # 2. 时序聚合层 (处理 30秒 = 15 * 2秒 的特征)
        # 我们会得到 15 个特征向量，用 LSTM 把它串起来
        self.temporal_aggregator = nn.LSTM(
            input_size=self.feature_dim, 
            hidden_size=64, 
            num_layers=1, 
            batch_first=True,
            bidirectional=True
        )
        
        # 3. 分类头
        self.classifier = nn.Sequential(
            nn.Linear(64*2, 32),
            nn.ReLU(),
            nn.Linear(32, 5) # 5分类: W, N1, N2, N3, R
        )
        
        # 这里的 15 是因为 3000点 / 200点 = 15段
        self.num_chunks = 15 
        self.chunk_size = 200

    def forward(self, x):
        # x input: [Batch, 1, 3000]
        batch_size = x.size(0)
        
        # --- 步骤 A: 切片 (Chunking) ---
        # 将 3000点 切成 15个 200点
        # [Batch, 1, 3000] -> [Batch, 1, 15, 200] -> [Batch*15, 1, 200]
        x_chunks = x.view(batch_size, 1, self.num_chunks, self.chunk_size)
        x_chunks = x_chunks.permute(0, 2, 1, 3).contiguous() # [Batch, 15, 1, 200]
        x_chunks = x_chunks.view(batch_size * self.num_chunks, 1, self.chunk_size)
        
        # --- 步骤 B: 通过旧模型提取特征 ---
        # 注意：这里调用你需要确认旧模型里哪个函数返回特征
        # 假设是 extract_features，或者直接调用 encoder
        # features shape: [Batch*15, 128, 1] (假设)
        if hasattr(self.ppg_encoder, 'encoder'):
            features = self.ppg_encoder.encoder(x_chunks)
        else:
            # 如果只能跑全图，就跑全图，取倒数第二层
            # 这取决于你旧模型的代码
            features = self.ppg_encoder(x_chunks) 
        
        # 展平特征: [Batch*15, 128]
        features = features.view(features.size(0), -1)
        
        # --- 步骤 C: 还原维度 ---
        # [Batch*15, 128] -> [Batch, 15, 128]
        # 现在我们对每个 Batch 有了一个长度为 15 的特征序列
        seq_features = features.view(batch_size, self.num_chunks, -1)
        
        # --- 步骤 D: 时序建模 (LSTM) ---
        # 让模型理解这 15 个片段的前后关系
        lstm_out, _ = self.temporal_aggregator(seq_features)
        # 取最后一个时间步，或者做平均
        # [Batch, 15, 128] -> [Batch, 128]
        final_feat = lstm_out[:, -1, :] 
        
        # --- 步骤 E: 分类 ---
        logits = self.classifier(final_feat)
        
        return logits
第四阶段：总结行动清单
立刻去 sleepdata.org 申请 MESA 访问权限。这是瓶颈，需要时间。

准备环境：确保你的环境中安装了 mne。

确认旧模型参数：去翻你的旧代码，确认 input_size 到底是 200 还是多少？如果是 200，且采样率是 100Hz，那就是 2秒。这个数字 200 将决定我们在 TransferSleepNet 里把 30秒切成几段。

等待下载：一旦拿到数据，使用上面的 preprocess_mesa.py 跑通一个文件，看看生成的 .npy 形状是否正确。

一旦你有数据了，我们可以马上开始编写训练脚本。这个方案不仅利用了你的权重，而且使用了 LSTM 处理 PPG 长时序列，这在论文中是一个非常大的加分项（Hierarchical Attention / Chunking Strategy）。