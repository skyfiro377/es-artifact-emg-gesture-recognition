import os
import numpy as np
from torch.utils.data import Dataset
import torch
from scipy import signal
from scipy.stats import truncnorm
def generate_artifact(
    fs,
    t,
    freq,
    uamp,
    damp,
    duty_cycle=0.2,
    waveform_type='square',
    noise_level=0.005,
    seed=21,
    R_skin=50e3,
    C_skin=150e-9,
    R_body=150,
):
    
    """生成电刺激伪影信号"""
    if seed is not None:
        np.random.seed(seed)
        
    artifact = np.zeros_like(t)
    zeropoint= np.zeros_like(t)
    period = 1/freq
    duration = len(t)/fs
    if (waveform_type == 'square') or (waveform_type =='biosquare'):  # 方波
        # 双向方波基础生成
        for i in range(int(duration * freq)):
            start_idx = int(i * period * fs)
            pulse_duration = int(duty_cycle * period * fs)
            mid_idx = start_idx + pulse_duration//2
            end_idx = start_idx + pulse_duration
            
            # 正负脉冲生成
            if end_idx < len(t):
                artifact[start_idx:mid_idx] = uamp
                artifact[mid_idx:end_idx] = -damp
                zeropoint[start_idx] = 1
                zeropoint[mid_idx] = 1
                zeropoint[end_idx-1] = 1
                
    elif waveform_type == 'triangle':  # 三角波
        for i in range(int(duration * freq)):
            start_idx = int(i * period * fs)
            pulse_duration = int(duty_cycle * period * fs)
            quarter_duration = pulse_duration // 4
            
            if start_idx + pulse_duration < len(t):
                # 正半周上升段
                rise_start = start_idx
                rise_end = rise_start + quarter_duration
                artifact[rise_start:rise_end] = np.linspace(0, uamp, quarter_duration)
                
                # 正半周下降段
                fall_start = rise_end
                fall_end = fall_start + quarter_duration
                artifact[fall_start:fall_end] = np.linspace(uamp, 0, quarter_duration)
                
                # 负半周下降段
                neg_fall_start = fall_end
                neg_fall_end = neg_fall_start + quarter_duration
                artifact[neg_fall_start:neg_fall_end] = np.linspace(0, -damp, quarter_duration)
                
                # 负半周上升段
                neg_rise_start = neg_fall_end
                neg_rise_end = neg_rise_start + quarter_duration
                artifact[neg_rise_start:neg_rise_end] = np.linspace(-damp, 0, quarter_duration)
            
    elif waveform_type == 'noise':  # 噪声波形
        # 使用截断正态分布，范围从 -damp 到 uamp
        # 计算截断参数
        lower_bound = -damp
        upper_bound = uamp
        mean = 0  # 均值保持为0
        # 假设标准差仍使用 uamp，可以根据需要调整
        std = uamp
        
        # 转换为truncnorm所需的参数
        a = (lower_bound - mean) / std
        b = (upper_bound - mean) / std
        
        # 生成截断正态分布随机数
        artifact = truncnorm.rvs(a, b, loc=mean, scale=std, size=len(t))
    # 添加高频开关噪声（仅对非噪声波形）
    def skin_electrode_model(input_signal,zeropoints, fs, R_skin, C_skin, R_body):
        """双并联RC电路模型模拟皮肤阻抗"""
        dt = 1/fs
        n = len(input_signal)
        V_out = np.zeros(n)
        Vc1 = 0  # 第一个电容电压
        Vc2 = 0  # 第二个电容电压
        Vmax= 0
        
        for i in range(n):
            I_in = input_signal[i]
        
            # 第一个RC并联模块
            dVc1 = (I_in - Vc1/R_skin) / C_skin * dt
            Vc1 += dVc1
            
            # 第二个RC并联模块
            dVc2 = (I_in - Vc2/R_skin) / C_skin * dt
            Vc2 += dVc2
            
            # 总输出电压
            V_out[i] = Vc1 + Vc2 + I_in * R_body
            if V_out[i]>Vmax:
                Vmax=V_out[i]
            
            # 当电流为零时重置电容电压
            if zeropoints[i] == 1 and waveform_type != 'noise':  # 噪声波形不重置
                Vc1 = Vc2 = 0
            

        V_out=V_out/Vmax*uamp
        return V_out
    if waveform_type == 'biosquare':
        pulse_duration = int(duty_cycle * period * fs)
        artifact = skin_electrode_model(
            input_signal=artifact,
            zeropoints=zeropoint,
            fs=fs,
            R_skin=R_skin,
            C_skin=C_skin,
            R_body=R_body
        )
    if waveform_type != 'noise':
        switch_noise = noise_level * uamp * np.random.randn(len(t))
        artifact += switch_noise * (artifact != 0).astype(float)

    return artifact

def lowpass1st1hz (fs,emgs):
    order = 1
    cutoff = 1 # cutoff frequency
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = signal.butter(order, normal_cutoff, 'lowpass')
    for _col in range(emgs.shape[1]):
        emgs[:,_col] = signal.filtfilt(b, a, emgs[:,_col])
    return emgs

def highpass5th10hz (fs,emgs):
    cutoff = 10 # cutoff frequency
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = signal.butter(5, normal_cutoff, 'highpass')
    for _col in range(emgs.shape[1]):
        emgs[:,_col] = signal.filtfilt(b, a, emgs[:,_col])
    return emgs

class Ninaprodb1(Dataset):
    def __init__(self, emgs, labels, cfg=None) -> None:
        super().__init__()
        self.emgs = emgs
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample = self.emgs[index]
        sample = torch.tensor(sample).float()
        sample = sample.unsqueeze(0)
        label = self.labels[index] - 14
        label = torch.tensor(label).long().squeeze()
        return sample, label
    
class Ninapro(Dataset):
    def __init__(self, emgs, labels, cfg=None) -> None:
        super().__init__()
        self.emgs = emgs
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample = self.emgs[index]
        sample = torch.tensor(sample).float()
        sample = sample.unsqueeze(0)
        label = self.labels[index]-1
        label = torch.tensor(label).long().squeeze()
        return sample, label
    
class CNN4M_process(Dataset):
    def __init__(self, emgs, labels, cfg=None) -> None:
        super().__init__()
        self.emgs = emgs
        self.labels = labels
        self.alpha = float(cfg.alpha)
        self.beta = float(cfg.beta)
        self.channel = cfg.channel
        self.height = cfg.height
        self.channel = cfg.channel

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample = self.emgs[index]
        sample = torch.tensor(sample).float()
        sample = (torch.abs(sample)*self.alpha) ** self.beta
        # print(f"原始数据范围: [{sample.min().item():.2f}, {sample.max().item():.2f}]")
        sample = torch.clamp(sample,0,255) / 255.0
        
        # sample = sample.view(self.channel,self.channel,self.height)
        # sample = sample.permute(1,0,2).contiguous().view(self.channel,self.channel*self.height)
        sample = sample.unsqueeze(0)
        # label = self.labels[index]-1
        
        label = torch.tensor(self.labels[index]-14).long()
        # print(self.labels.shape)
        return sample, label
    
class CNN4M_processself(Dataset):
    def __init__(self, emgs, labels, cfg=None) -> None:
        super().__init__()
        self.emgs = emgs
        self.labels = labels
        self.alpha = float(cfg.alpha)
        self.beta = float(cfg.beta)
        self.channel = cfg.channel
        self.height = cfg.height
        self.channel = cfg.channel

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample = self.emgs[index]
        sample = torch.tensor(sample).float()
        sample = (torch.abs(sample)*self.alpha) ** self.beta
        # print(f"原始数据范围: [{sample.min().item():.2f}, {sample.max().item():.2f}]")
        sample = torch.clamp(sample,0,255) / 255.0
        
        # sample = sample.view(self.channel,self.channel,self.height)
        # sample = sample.permute(1,0,2).contiguous().view(self.channel,self.channel*self.height)
        sample = sample.unsqueeze(0)
        # label = self.labels[index]-1
        
        label = torch.tensor(self.labels[index]-1).long()
        # print(self.labels.shape)
        return sample, label
    
class CNN4M_geforce(Dataset):
    def __init__(self, emgs, labels, cfg=None) -> None:
        super().__init__()
        self.emgs = emgs
        self.labels = labels
        self.alpha = float(cfg.alpha)
        self.beta = float(cfg.beta)
        self.channel = cfg.channel
        self.height = cfg.height
        self.channel = cfg.channel

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample = self.emgs[index]
        sample = torch.tensor(sample).float()
        sample = (torch.abs(sample)*self.alpha) ** self.beta
        # print(f"原始数据范围: [{sample.min().item():.2f}, {sample.max().item():.2f}]")
        sample = torch.clamp(sample,0,4095) / 4095.0
        
        # sample = sample.view(self.channel,self.channel,self.height)
        # sample = sample.permute(1,0,2).contiguous().view(self.channel,self.channel*self.height)
        sample = sample.unsqueeze(0)
        # label = self.labels[index]-1
        
        label = torch.tensor(self.labels[index]-1).long()
        # print(self.labels.shape)
        return sample, label
    
process_dict = {
    'CNN4M':CNN4M_process,
    'CNN4Mself':CNN4M_processself,
    'CNN4Mgeforce':CNN4M_geforce,
    'Nina':Ninapro,
    'Ninadb1':Ninaprodb1,
}