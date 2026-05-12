import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from yacs.config import CfgNode as CN
from torch.utils.data import DataLoader
from .processes import *
from process.filter.adaptive_filter import AdaptiveFilter, main_processing_loop
from process.filter.comb_filter import CombFilter
from process.filter.advanced_filters import (
    wavelet_denoise_multichannel,
    bss_ica_artifact_removal,
    deep_filter_denoise_multichannel,
)
import matplotlib.pyplot as plt


def apply_basic_filter_pipeline(emgs, fs, filters):
    """
    Basic preprocessing after stimulation-artifact suppression.
    Supported values:
    - None / nopass
    - highpass
    - lowpass
    """
    if filters == "highpass":
        return highpass5th10hz(fs, emgs)
    if filters == "lowpass":
        return lowpass1st1hz(fs, emgs)
    return emgs


def apply_stim_artifact_filter_pipeline(emgs, fs, stim, fesfs=None):
    """
    Stimulation-artifact suppression methods.
    Supported values:
    - stim / None
    - comb
    - adapt
    - comb_adapt
    - wavelet
    - bss_ica
    - wavelet+bss_ica
    - dlfilter
    """
    if stim == "wavelet":
        return wavelet_denoise_multichannel(emgs, wavelet="db4", level=4, threshold_scale=1.0)
    if stim == "bss_ica":
        return bss_ica_artifact_removal(emgs, fs=fs, fes_freq=fesfs, attenuation=0.25, random_state=21)
    if stim == "wavelet+bss_ica":
        emgs = wavelet_denoise_multichannel(emgs, wavelet="db4", level=4, threshold_scale=1.0)
        return bss_ica_artifact_removal(emgs, fs=fs, fes_freq=fesfs, attenuation=0.25, random_state=21)
    if stim == "dlfilter":
        ckpt = os.environ.get("DEEP_DENOISER_CHECKPOINT")
        if not ckpt:
            raise ValueError("DEEP_DENOISER_CHECKPOINT is not set for dlfilter.")
        return deep_filter_denoise_multichannel(emgs, checkpoint_path=ckpt)
    return emgs


def get_dataloader_db1(cfg, path_s,num_workers,filters=None):
    seq_lens = cfg.seq_lens
    step = cfg.step
    emgs = np.loadtxt(os.path.join(path_s, 'emg.txt'))[:,:cfg.channel]
    labels = np.loadtxt(os.path.join(path_s, 'restimulus.txt'))
    repetitions = np.loadtxt(os.path.join(path_s, 'rerepetition.txt'))
    fs = 100
    emgs = apply_basic_filter_pipeline(emgs, fs=fs, filters=filters)
    
    # # u-law normalization
    # u = 256
    # emgs = np.sign(emgs) * np.log(1+u*abs(emgs))/np.log(1+u)
    
    # 训练样本和测试样本的分割(抛去过渡段)
    length_dots = len(labels)
    data_train = []
    labels_train = []
    data_val = []
    labels_val = []
    for seq_len in seq_lens:
        for idx in range(0, length_dots - length_dots%seq_len - seq_len + 1, step):
            if labels[idx]>13 and labels[idx]<31 and labels[idx+seq_len-1]>13 and labels[idx+seq_len-1]<31 and labels[idx]==labels[idx+seq_len-1]:
                repetition = repetitions[idx]
                if repetition in [2,5,7]: # val dataset
                    data_val.append(emgs[idx:idx+seq_len,:])
                    labels_val.append(labels[idx])
                else: # 训练集
                    data_train.append(emgs[idx:idx+seq_len,:])
                    labels_train.append(labels[idx])
    trainset = process_dict[cfg.process](data_train, labels_train,cfg)
    valset = process_dict[cfg.process](data_val, labels_val,cfg)
    train_loader = DataLoader(trainset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=True)
    val_loader = DataLoader(valset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)
    return train_loader, val_loader

def get_dataloader_db2(cfg, path_s,num_workers,filters=None):
    seq_lens = cfg.seq_lens
    step = cfg.step
    emgs = np.loadtxt(os.path.join(path_s, 'emg.txt'))[:,:cfg.channel]
    labels = np.loadtxt(os.path.join(path_s, 'restimulus.txt'))
    repetitions = np.loadtxt(os.path.join(path_s, 'rerepetition.txt'))
    fs = 2000
    emgs = apply_basic_filter_pipeline(emgs, fs=fs, filters=filters)
    
    # # u-law normalization
    # u = 256
    # emgs = np.sign(emgs) * np.log(1+u*abs(emgs))/np.log(1+u)
    
    # 训练样本和测试样本的分割(抛去过渡段)
    length_dots = len(labels)
    data_train = []
    labels_train = []
    data_val = []
    labels_val = []
    for seq_len in seq_lens:
        for idx in range(0, length_dots - length_dots%seq_len - seq_len + 1, step):
            if labels[idx]>0 and labels[idx+seq_len-1]>0 and labels[idx]==labels[idx+seq_len-1]:
                repetition = repetitions[idx]
                if repetition in [2,5]: # val dataset
                    data_val.append(emgs[idx:idx+seq_len,:])
                    labels_val.append(labels[idx])
                else: # 训练集
                    data_train.append(emgs[idx:idx+seq_len,:])
                    labels_train.append(labels[idx])
    # print("Unique labels in labels:", np.unique(labels))  # 查看实际存在的标签值
    # print("Number of classes:", len(np.unique(labels)))  # 查看实际类别数
    # print("Unique labels in labels_val:", np.unique(labels_val))  # 查看实际存在的标签值
    # print("Number of classes:", len(np.unique(labels_val)))  # 查看实际类别数
    # print("Unique labels in labels_train:", np.unique(labels_train))  # 查看实际存在的标签值
    # print("Number of classes:", len(np.unique(labels_train)))  # 查看实际类别数
    # print("Number of labels:", len(labels_train))  # 查看实际类别数
    trainset = process_dict[cfg.process](data_train, labels_train,cfg)
    valset = process_dict[cfg.process](data_val, labels_val,cfg)
    train_loader = DataLoader(trainset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=True)
    val_loader = DataLoader(valset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)
    return train_loader, val_loader

def get_dataloader_db5(cfg, path_s,num_workers,filters=None):
    seq_lens = cfg.seq_lens
    step = cfg.step
    emgs = np.loadtxt(os.path.join(path_s, 'emg.txt'))[:,:cfg.channel]
    labels = np.loadtxt(os.path.join(path_s, 'restimulus.txt'))
    repetitions = np.loadtxt(os.path.join(path_s, 'rerepetition.txt'))
    fs = 200
    emgs = apply_basic_filter_pipeline(emgs, fs=fs, filters=filters)
    
    # # u-law normalization
    # u = 256
    # emgs = np.sign(emgs) * np.log(1+u*abs(emgs))/np.log(1+u)
    
    # 训练样本和测试样本的分割(抛去过渡段)
    length_dots = len(labels)
    data_train = []
    labels_train = []
    data_val = []
    labels_val = []
    for seq_len in seq_lens:
        for idx in range(0, length_dots - length_dots%seq_len - seq_len + 1, step):
            if labels[idx]>0 and labels[idx+seq_len-1]>0 and labels[idx]==labels[idx+seq_len-1]:
                repetition = repetitions[idx]
                if repetition in [2,5]: # val dataset
                    data_val.append(emgs[idx:idx+seq_len,:])
                    labels_val.append(labels[idx])
                else: # 训练集
                    data_train.append(emgs[idx:idx+seq_len,:])
                    labels_train.append(labels[idx])
    trainset = process_dict[cfg.process](data_train, labels_train,cfg)
    valset = process_dict[cfg.process](data_val, labels_val,cfg)
    train_loader = DataLoader(trainset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=True)
    val_loader = DataLoader(valset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)
    return train_loader, val_loader

def get_dataloader_self(cfg, path_s,num_workers,filters=None):
    seq_lens = cfg.seq_lens
    step = cfg.step
    emgs = np.loadtxt(os.path.join(path_s, 'emg.txt'))
    labels = np.loadtxt(os.path.join(path_s, 'restimulus.txt'))
    repetitions = np.loadtxt(os.path.join(path_s, 'rerepetition.txt'))

    # 训练样本和测试样本的分割(抛去过渡段)
    length_dots = len(labels)
    data_train = []
    labels_train = []
    data_val = []
    labels_val = []
    for seq_len in seq_lens:
        for idx in range(0, length_dots - length_dots%seq_len - seq_len + 1, step):
            if labels[idx]>0 and labels[idx+seq_len-1]>0 and labels[idx]==labels[idx+seq_len-1]:
                repetition = repetitions[idx]
                if repetition in [2,5,7]: # val dataset
                    data_val.append(emgs[idx:idx+seq_len,:])
                    labels_val.append(labels[idx])
                else: # 训练集
                    data_train.append(emgs[idx:idx+seq_len,:])
                    labels_train.append(labels[idx])
                    
    trainset = process_dict[cfg.process](data_train, labels_train,cfg)
    valset = process_dict[cfg.process](data_val, labels_val,cfg)
    train_loader = DataLoader(trainset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=True)
    val_loader = DataLoader(valset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)
    return train_loader, val_loader

def get_stim_db1(cfg, path_s,num_workers,filters,fesfs,amp,stim,wave_form):
    seq_lens = cfg.seq_lens
    step = cfg.step
    emgs = np.loadtxt(os.path.join(path_s, 'emg.txt'))[:,:cfg.channel]
    labels = np.loadtxt(os.path.join(path_s, 'restimulus.txt'))
    repetitions = np.loadtxt(os.path.join(path_s, 'rerepetition.txt'))
    fs = 100 # sample rate: 100Hz
    n_samples,chan = emgs.shape
    t = np.arange(n_samples) / fs
    uamp=cfg.uplimit*amp*0.01
    damp=cfg.downlimit*amp*0.01
    artifact_signal = generate_artifact(fs, t, fesfs, uamp,damp, 1,wave_form)
    artifact_to_add = artifact_signal * (labels != 0).astype(float)
    signals = np.zeros_like(emgs)
    
    comb_filter = CombFilter(fes_freq=fesfs, Fs=fs, a=-1)
    adapt_filter = AdaptiveFilter(M=6, N=40)
    for ch in range(emgs.shape[1]):
        raw_emg = emgs[:, ch]
        # 只在运动期间添加电刺激
        combined_signal = raw_emg + artifact_to_add
         # 添加上下限限制
        combined_signal = np.clip(combined_signal, -cfg.downlimit, cfg.uplimit)
        
        if stim == 'comb':
            signals[:, ch] = comb_filter.process_signal(combined_signal)
        elif stim == 'adapt':
            signals[:, ch] = adapt_filter.process_signal(combined_signal)
        elif stim == 'comb_adapt':
            signals[:, ch] = adapt_filter.process_signal(comb_filter.process_signal(combined_signal))
        else:
            signals[:, ch] = combined_signal

    emgs = apply_stim_artifact_filter_pipeline(signals, fs=fs, stim=stim, fesfs=fesfs)
    emgs = apply_basic_filter_pipeline(emgs, fs=fs, filters=filters)

    # # u-law normalization
    # u = 256
    # emgs = np.sign(emgs) * np.log(1+u*abs(emgs))/np.log(1+u)
    
    # 训练样本和测试样本的分割(抛去过渡段)
    length_dots = len(labels)
    data_train = []
    labels_train = []
    data_val = []
    labels_val = []
    for seq_len in seq_lens:
        for idx in range(0, length_dots - length_dots%seq_len - seq_len + 1, step):
            if labels[idx]>13 and labels[idx]<31 and labels[idx+seq_len-1]>13 and labels[idx+seq_len-1]<31 and labels[idx]==labels[idx+seq_len-1]:
                repetition = repetitions[idx]
                if repetition in [2,5,7]: # val dataset
                    data_val.append(emgs[idx:idx+seq_len,:])
                    labels_val.append(labels[idx])
                else: # 训练集
                    data_train.append(emgs[idx:idx+seq_len,:])
                    labels_train.append(labels[idx])
    trainset = process_dict[cfg.process](data_train, labels_train,cfg)
    valset = process_dict[cfg.process](data_val, labels_val,cfg)
    train_loader = DataLoader(trainset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=True)
    val_loader = DataLoader(valset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)
    return train_loader, val_loader

def get_stim_db2(cfg, path_s,num_workers,filters,fesfs,amp,stim,wave_form):
    seq_lens = cfg.seq_lens
    step = cfg.step
    emgs = np.loadtxt(os.path.join(path_s, 'emg.txt'))[:,:cfg.channel]
    labels = np.loadtxt(os.path.join(path_s, 'restimulus.txt'))
    repetitions = np.loadtxt(os.path.join(path_s, 'rerepetition.txt'))
    fs = 2000 # sample rate: 100Hz
    n_samples,chan = emgs.shape
    t = np.arange(n_samples) / fs
    uamp=cfg.uplimit*amp*0.01
    damp=cfg.downlimit*amp*0.01
    artifact_signal = generate_artifact(fs, t, fesfs, uamp,damp, 1,wave_form)
    artifact_to_add = artifact_signal * (labels != 0).astype(float)
    signals = np.zeros_like(emgs)
    
    comb_filter = CombFilter(fes_freq=fesfs, Fs=fs, a=-1)
    adapt_filter = AdaptiveFilter(M=6, N=40)
    for ch in range(emgs.shape[1]):
        raw_emg = emgs[:, ch]
        # 只在运动期间添加电刺激
        combined_signal = raw_emg + artifact_to_add
        # 添加上下限限制
        combined_signal = np.clip(combined_signal, -cfg.downlimit, cfg.uplimit)
        if stim == 'comb':
            signals[:, ch] = comb_filter.process_signal(combined_signal)
        elif stim == 'adapt':
            signals[:, ch] = adapt_filter.process_signal(combined_signal)
        elif stim == 'comb_adapt':
            signals[:, ch] = adapt_filter.process_signal(comb_filter.process_signal(combined_signal))
        else:
            signals[:, ch] = combined_signal

    emgs = apply_stim_artifact_filter_pipeline(signals, fs=fs, stim=stim, fesfs=fesfs)
    emgs = apply_basic_filter_pipeline(emgs, fs=fs, filters=filters)

    # # u-law normalization
    # u = 256
    # emgs = np.sign(emgs) * np.log(1+u*abs(emgs))/np.log(1+u)
    
    # 训练样本和测试样本的分割(抛去过渡段)
    length_dots = len(labels)
    data_train = []
    labels_train = []
    data_val = []
    labels_val = []
    for seq_len in seq_lens:
        for idx in range(0, length_dots - length_dots%seq_len - seq_len + 1, step):
            if labels[idx]>0 and labels[idx+seq_len-1]>0 and labels[idx]==labels[idx+seq_len-1]:
                repetition = repetitions[idx]
                if repetition in [2,5]: # val dataset
                    data_val.append(emgs[idx:idx+seq_len,:])
                    labels_val.append(labels[idx])
                else: # 训练集
                    data_train.append(emgs[idx:idx+seq_len,:])
                    labels_train.append(labels[idx])
    trainset = process_dict[cfg.process](data_train, labels_train,cfg)
    valset = process_dict[cfg.process](data_val, labels_val,cfg)
    train_loader = DataLoader(trainset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=True)
    val_loader = DataLoader(valset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)
    return train_loader, val_loader

def get_stim_db5(cfg, path_s,num_workers,filters,fesfs,amp,stim,wave_form):
    seq_lens = cfg.seq_lens
    step = cfg.step
    emgs = np.loadtxt(os.path.join(path_s, 'emg.txt'))[:,:cfg.channel]
    labels = np.loadtxt(os.path.join(path_s, 'restimulus.txt'))
    repetitions = np.loadtxt(os.path.join(path_s, 'rerepetition.txt'))
    fs = 200 # sample rate: 100Hz
    n_samples,chan = emgs.shape
    t = np.arange(n_samples) / fs
    uamp=cfg.uplimit*amp*0.01
    damp=cfg.downlimit*amp*0.01
    artifact_signal = generate_artifact(fs, t, fesfs, uamp,damp, 1,wave_form)
    artifact_to_add = artifact_signal * (labels != 0).astype(float)
    signals = np.zeros_like(emgs)
    
    comb_filter = CombFilter(fes_freq=fesfs, Fs=fs, a=-1)
    adapt_filter = AdaptiveFilter(M=6, N=40)
    for ch in range(emgs.shape[1]):
        raw_emg = emgs[:, ch]
        # 只在运动期间添加电刺激
        combined_signal = raw_emg + artifact_to_add
        # 添加上下限限制
        combined_signal = np.clip(combined_signal, -cfg.downlimit, cfg.uplimit)
        if stim == 'comb':
            signals[:, ch] = comb_filter.process_signal(combined_signal)
        elif stim == 'adapt':
            signals[:, ch] = adapt_filter.process_signal(combined_signal)
        elif stim == 'comb_adapt':
            signals[:, ch] = adapt_filter.process_signal(comb_filter.process_signal(combined_signal))
        else:
            signals[:, ch] = combined_signal

    emgs = apply_stim_artifact_filter_pipeline(signals, fs=fs, stim=stim, fesfs=fesfs)
    emgs = apply_basic_filter_pipeline(emgs, fs=fs, filters=filters)


    
    # # u-law normalization
    # u = 256
    # emgs = np.sign(emgs) * np.log(1+u*abs(emgs))/np.log(1+u)
    
    # 训练样本和测试样本的分割(抛去过渡段)
    length_dots = len(labels)
    data_train = []
    labels_train = []
    data_val = []
    labels_val = []
    for seq_len in seq_lens:
        for idx in range(0, length_dots - length_dots%seq_len - seq_len + 1, step):
            if labels[idx]>0 and labels[idx+seq_len-1]>0 and labels[idx]==labels[idx+seq_len-1]:
                repetition = repetitions[idx]
                if repetition in [2,5]: # val dataset
                    data_val.append(emgs[idx:idx+seq_len,:])
                    labels_val.append(labels[idx])
                else: # 训练集
                    data_train.append(emgs[idx:idx+seq_len,:])
                    labels_train.append(labels[idx])
    trainset = process_dict[cfg.process](data_train, labels_train,cfg)
    valset = process_dict[cfg.process](data_val, labels_val,cfg)
    train_loader = DataLoader(trainset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=True)
    val_loader = DataLoader(valset, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)
    return train_loader, val_loader

if __name__ == "__main__":
    with open('./dataloaders/cfgs/Nina_db5_200_stim.yaml') as cfg_file:
        cfg = CN.load_cfg(cfg_file)
        print('Successfully loading the config file...')
        dataCfg = cfg['DatasetConfig']
        paths_s = glob.glob(os.path.join(dataCfg.root_path, 's1'))
        train_loader, val_loader ,artifact_to_add,emgs,t= get_stim_db5(dataCfg, paths_s[0],1,'nopass',50,100,'stim')
        print('Successfully get dataloader of Ninapro dataset...')
        plt.subplot(2, 1, 1)
        plt.plot(t, artifact_to_add, 'b-', label='Real Data')
        plt.title('Measured TENS Response')
        plt.ylabel('Voltage (μV)')
        plt.grid(True)
        plt.legend()
        
        plt.subplot(2, 2, 1)
        plt.plot(t, emgs[:,1], 'b-', label='Real Data')
        plt.title('Measured TENS Response')
        plt.ylabel('Voltage (μV)')
        plt.grid(True)
        plt.legend()
        plt.show()
        # emg, label = iter(train_loader).next()
        # print(emg.shape, label.shape)
