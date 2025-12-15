import os
import h5py
import glob
import random
import numpy as np
from scipy import stats as st
import torch
from torch.utils import data

from modules.util import (get_bidmc_num, make_filter_tbme_num, rpeak_detection)


class PPGDataset(data.Dataset):
    def __init__(self, data_dir: str):
        if not os.path.exists(data_dir):
            raise FileNotFoundError
        self.filepaths = glob.glob(os.path.join(data_dir, '*.npy'))
        self.filepaths = sorted(self.filepaths)
        self.num_file = len(self.filepaths)

    def __getitem__(self, idx: int):
        pair = np.load(self.filepaths[idx])
        ppg = torch.from_numpy(pair[0].reshape(1, -1)).type(torch.FloatTensor)
        ecg = torch.from_numpy(pair[1].reshape(1, -1)).type(torch.FloatTensor)

        return {'ppg': ppg, 'ecg': ecg, 'path': self.filepaths[idx]}

    def __len__(self):
        return self.num_file


class BIDMCDataset(PPGDataset):
    def __init__(self, sigma=1., is_train=True, use_aug=True, scaled_exp=True):
        if is_train:  # hard code data_dir
            data_dir = os.path.join(
                'data', 'bidmc', 'bidmc-filtered-train')
        else:
            data_dir = os.path.join(
                'data', 'bidmc', 'bidmc-filtered-test')
        if not os.path.exists(data_dir):
            raise FileNotFoundError
        if not os.path.exists(data_dir):
            raise FileNotFoundError
        self.filepaths = glob.glob(os.path.join(data_dir, '*.npy'))
        self.filepaths = sorted(self.filepaths)
        self.num_file = len(self.filepaths)
        self.max_ins = max(
            [get_bidmc_num(os.path.basename(path))for path in self.filepaths])
        self.ws = 256  # training window size
        self.all_ws = 512  # full window size
        self.is_train = is_train
        self.use_aug = use_aug  # data augmentation
        self.rand_range = [-64, 64]
        self.sampling_rate = 125.
        self.sigma = sigma
        self.scaled_exp = scaled_exp

    # def expand_rpeaks(self, rpeaks):
    #     if len(rpeaks) == 0:
    #         return np.zeros(self.all_ws), np.zeros(self.all_ws)
    #     normal_rpeaks = np.zeros(self.all_ws)
    #     onehot_rpeaks = np.zeros(self.all_ws)
    #     for rpeak in rpeaks:
    #         nor_rpeaks = st.norm.pdf(
    #             np.arange(0, self.all_ws), loc=rpeak, scale=self.sigma)
    #         normal_rpeaks = normal_rpeaks + nor_rpeaks
    #         # onthot expands (-50 ~ +70)
    #         st_ix = np.clip(
    #             rpeak-50//(1000/self.sampling_rate), 0, self.all_ws)
    #         ed_ix = np.clip(
    #             rpeak+70//(1000/self.sampling_rate), 0, self.all_ws)
    #         st_ix = np.long(st_ix)
    #         ed_ix = np.long(ed_ix)
    #         onehot_rpeaks[st_ix:ed_ix] = 1
    #     # scale to [0, 1]
    #     if self.scaled_exp:
    #         normal_rpeaks = (normal_rpeaks - np.min(normal_rpeaks))
    #         normal_rpeaks = normal_rpeaks/np.ptp(normal_rpeaks)
    #     return np.array(normal_rpeaks), np.array(onehot_rpeaks)

    def expand_rpeaks(self, rpeaks):
        if len(rpeaks) == 0:
            return np.zeros(self.all_ws, dtype=np.float32), np.zeros(self.all_ws, dtype=np.float32)
        normal_rpeaks = np.zeros(self.all_ws, dtype=np.float32)
        onehot_rpeaks = np.zeros(self.all_ws, dtype=np.float32)
        for rpeak in rpeaks:
            nor_rpeaks = st.norm.pdf(np.arange(0, self.all_ws), loc=rpeak, scale=self.sigma)
            normal_rpeaks += nor_rpeaks
            st_ix = np.clip(rpeak - 50 // (1000 / self.sampling_rate), 0, self.all_ws)
            ed_ix = np.clip(rpeak + 70 // (1000 / self.sampling_rate), 0, self.all_ws)

            st_ix = int(st_ix)
            ed_ix = int(ed_ix)
            onehot_rpeaks[st_ix:ed_ix] = 1
        if self.scaled_exp:
            normal_rpeaks = (normal_rpeaks - np.min(normal_rpeaks)) / np.ptp(normal_rpeaks)
        return normal_rpeaks, onehot_rpeaks

    def __getitem__(self, idx: int):
        pair = np.load(self.filepaths[idx])
        ppg = torch.from_numpy(pair[0].reshape(1, -1)).type(torch.FloatTensor)
        ecg = torch.from_numpy(pair[1].reshape(1, -1)).type(torch.FloatTensor)
        # rpeak detection
        rpeaks = rpeak_detection(pair[1], self.sampling_rate)
        normal_rpeaks, onehot_rpeaks = self.expand_rpeaks(rpeaks)
        exp_rpeaks = torch.from_numpy(
            normal_rpeaks.reshape(1, -1)).type(torch.FloatTensor)
        rpeaks_arr = torch.from_numpy(
            onehot_rpeaks.reshape(1, -1)).type(torch.LongTensor)
        # random index [-64, 64]
        if self.use_aug:
            rand = random.randint(self.rand_range[0], self.rand_range[1])
        else:
            rand = 0
        st_ix = int((self.all_ws-self.ws)*0.5+rand)
        ed_ix = st_ix + self.ws
        return {'ppg': ppg[:, st_ix:ed_ix],
                'ecg': ecg[:, st_ix:ed_ix],
                'path': self.filepaths[idx],
                'rpeaks_arr': rpeaks_arr[:, st_ix:ed_ix],
                'exp_rpeaks': exp_rpeaks[:, st_ix:ed_ix]}


class UQVITDataset(PPGDataset):
    def __init__(self, sigma=1., is_train=True, use_aug=True, scaled_exp=True):
        if is_train:  # hard code data_dir
            data_dir = os.path.join(
                'data', 'uqvitalsigns', 'uqvitalsignsdata-train')
        else:
            data_dir = os.path.join(
                'data', 'uqvitalsigns', 'uqvitalsignsdata-test')
        if not os.path.exists(data_dir):
            raise FileNotFoundError
        self.filepaths = glob.glob(os.path.join(data_dir, '*.npy'))
        self.filepaths = sorted(self.filepaths)
        self.num_file = len(self.filepaths)
        self.max_ins = max(
            [get_bidmc_num(os.path.basename(path))for path in self.filepaths])
        self.ws = 200  # training window size
        self.all_ws = 400  # full window size
        self.is_train = is_train
        self.use_aug = use_aug  # data augmentation
        self.rand_range = [-50, 50]
        self.sampling_rate = 100.
        self.sigma = sigma
        self.scaled_exp = scaled_exp

    def expand_rpeaks(self, rpeaks):
        if len(rpeaks) == 0:
            return np.zeros(self.all_ws), np.zeros(self.all_ws)
        normal_rpeaks = np.zeros(self.all_ws)
        onehot_rpeaks = np.zeros(self.all_ws)
        for rpeak in rpeaks:
            nor_rpeaks = st.norm.pdf(
                np.arange(0, self.all_ws), loc=rpeak, scale=self.sigma)
            normal_rpeaks = normal_rpeaks + nor_rpeaks
            # onthot expands (-50 ~ +70)
            st_ix = np.clip(
                rpeak-50//(1000/self.sampling_rate), 0, self.all_ws)
            ed_ix = np.clip(
                rpeak+70//(1000/self.sampling_rate), 0, self.all_ws)
            st_ix = int(st_ix)
            ed_ix = int(ed_ix)
            onehot_rpeaks[st_ix:ed_ix] = 1
        # scale to [0, 1]
        if self.scaled_exp:
            normal_rpeaks = (normal_rpeaks - np.min(normal_rpeaks))
            normal_rpeaks = normal_rpeaks/np.ptp(normal_rpeaks)
        return np.array(normal_rpeaks), np.array(onehot_rpeaks)

    def __getitem__(self, idx: int):
        pair = np.load(self.filepaths[idx])
        ppg = torch.from_numpy(pair[0].reshape(1, -1)).type(torch.FloatTensor)
        ecg = torch.from_numpy(pair[1].reshape(1, -1)).type(torch.FloatTensor)
        # rpeak detection
        rpeaks = rpeak_detection(pair[1], self.sampling_rate)
        normal_rpeaks, onehot_rpeaks = self.expand_rpeaks(rpeaks)
        exp_rpeaks = torch.from_numpy(
            normal_rpeaks.reshape(1, -1)).type(torch.FloatTensor)
        rpeaks_arr = torch.from_numpy(
            onehot_rpeaks.reshape(1, -1)).type(torch.LongTensor)
        # random index [-50, 50]
        if self.use_aug:
            rand = random.randint(self.rand_range[0], self.rand_range[1])
        else:
            rand = 0
        st_ix = int((self.all_ws-self.ws)*0.5+rand)
        ed_ix = st_ix + self.ws
        return {'ppg': ppg[:, st_ix:ed_ix],
                'ecg': ecg[:, st_ix:ed_ix],
                'path': self.filepaths[idx],
                'rpeaks_arr': rpeaks_arr[:, st_ix:ed_ix],
                'exp_rpeaks': exp_rpeaks[:, st_ix:ed_ix]}


class TBMEDataset(UQVITDataset):
    def __init__(self, data_dir: str, case_id, is_train=True):
        if not os.path.exists(data_dir):
            raise FileNotFoundError
        self.filepaths = glob.glob(os.path.join(data_dir, '*.npy'))
        self.filepaths = sorted(self.filepaths)
        if case_id is not None:
            tbme_filter = make_filter_tbme_num(case_id)
            self.filepaths = list(
                filter(tbme_filter, self.filepaths))
        self.num_file = len(self.filepaths)
        self.max_ins = max(
            [get_bidmc_num(os.path.basename(path))for path in self.filepaths])
        # print([get_bidmc_num(path)for path in self.filepaths])
        self.ws = 600
        self.all_ws = 1200
        self.is_train = is_train
        self.rand_range = [-150, 150]
        self.sampling_rate = 300.


datasets = {
    'UQVIT': UQVITDataset,
    'BIDMC': BIDMCDataset,
}


class DALIADataset(data.Dataset):
    def __init__(self, sigma=1.0, is_train=True, use_aug=True):
        """
        修正后的初始化函数：
        1. 移除了 h5_path 参数（改为内部硬编码）。
        2. 增加了 sigma, use_aug 参数（为了兼容 Trainer 的调用）。
        """
        super().__init__()
        import h5py

        # --- 请确认这里的路径是正确的 ---
        self.h5_path = r"D:\Master_Ulm\25ws\Project_Medical_Wearables\ppg2ecg-pytorch-master\data\DALIA_S1_S15.h5"
        # ------------------------------

        # 检查文件是否存在
        if not os.path.exists(self.h5_path):
            raise FileNotFoundError(f"HDF5 file not found at: {self.h5_path}")

        # 打开文件读取数据长度
        with h5py.File(self.h5_path, 'r') as hf:
            self.data_len = hf['ppg'].shape[0]

        # 训练/测试集划分 (80% / 20%)
        split_idx = int(self.data_len * 0.8)
        if is_train:
            self.indices = range(0, split_idx)
        else:
            self.indices = range(split_idx, self.data_len)

        # 保存参数 (虽然 DALIA 可能暂时不用 sigma 做高斯扩展，但要留着接口)
        self.sigma = sigma
        self.use_aug = use_aug

    def __getitem__(self, idx):
        # 映射到真实的全局索引
        real_idx = self.indices[idx]

        with h5py.File(self.h5_path, 'r') as hf:
            # 读取数据
            ppg = torch.from_numpy(hf['ppg'][real_idx]).type(torch.FloatTensor)
            ecg = torch.from_numpy(hf['ecg'][real_idx]).type(torch.FloatTensor)
            acc = torch.from_numpy(hf['acc'][real_idx]).type(torch.FloatTensor)

        return {
            'ppg': ppg,
            'ecg': ecg,
            'acc': acc,
            # 占位符，防止 Trainer 报错
            'rpeaks_arr': torch.zeros(1),
            'exp_rpeaks': torch.zeros(1),
            'path': f'sample_{real_idx}.npy'
        }

    def __len__(self):
        return len(self.indices)