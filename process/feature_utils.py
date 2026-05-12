import numpy as np
from scipy.signal import welch,stft,lfilter
from scipy.linalg import hankel,toeplitz
# import pywt


def MAV(data):
    '''
        data.shape: (n, ch)
        return shape: (ch, )
    '''
    # print('MAV processing')
    return np.mean(np.abs(data), axis=0)

def WMAV(data):
    # print('WMAV processing')
    n = data.shape[0]
    w = np.logical_and(0.25*n <= data, data <= 0.75*n)
    w = np.where(w, 1.0, 0.5)

    return np.mean(w * np.abs(data), axis=0)

def SSC(data, threshold=10e-7):
    # print('SSC processing')
    delta = np.flip(np.diff(np.flip(data, axis=0), axis=0)[:-1], axis=0) * \
            np.diff(data, axis=0)[:-1]
    return np.sum(np.where(delta >= threshold, 1.0, 0.), axis=0)

def ZC(data, threshold=10e-7):
    # print('ZC processing')
    abs_diff = np.abs(np.diff(data, axis=0))
    sign = np.diff(np.sign(data), axis=0)
    log = np.logical_and(sign != 0, abs_diff > threshold)
    return np.sum(log, axis=0)

def WA(data, threshold=10e-7):
    # print('WA processing')
    return np.sum(np.abs(np.fft.fft(data))**2, axis=0)

def WL(data):
    # print('WL processing')
    return np.sum(np.abs(np.diff(data, axis=0)), axis=0)

def RMS(data):
    # print('RMS processing')
    return np.sqrt(np.mean(data**2, axis=0))

def STD(data):
    # print('STD processing')
    return np.std(data, axis=0)

def SSI(data):
    # print('SSI processing')
    return np.sum(data**2, axis=0)

def VAR(data):
    # print('VAR processing')
    return np.var(data, axis=0)

def AAC(data):
    # print('AAC processing')
    return np.mean(np.diff(data, axis=0), axis=0)

def MEAN(data):
    # print('MEAN processing')
    return np.mean(data, axis=0)

def fft_features(signal):#功率谱
    # 快速傅里叶变换
    fft_result = np.fft.fft(signal)
    # 取绝对值并计算功率谱
    power_spectrum = np.abs(fft_result)**2
    return power_spectrum

def psd_features(signal, fs=2000):#功率谱密度
    f, Pxx = welch(signal, fs, nperseg=1024)
    return Pxx

# def wavelet_features(signal, wave='db4'):#小波变换
#     coeffs = pywt.wavedec(signal, wave)
#     return coeffs

def stft_features(signal, fs=2000): #短时傅里叶变换
    f, t, Zxx = stft(signal, fs=fs)
    return Zxx

def extract_TD_features(signal):
    """
    提取时域特征组合（MAV/ZC/WL/SSC）
    输入：sEMG信号（1D数组）
    返回：MAV, ZC, WL, SSC 特征值
    """
    # 均值绝对值 MAV
    mav = np.mean(np.abs(signal))
    
    # 过零率 ZC
    zc = np.sum(np.diff(np.sign(signal)) != 0) / len(signal)
    
    # 波长 WL
    wl = np.sum(np.abs(np.diff(signal)))
    
    # 斜率符号变化 SSC
    ssc = 0
    for i in range(1, len(signal)-1):
        delta1 = signal[i] - signal[i-1]
        delta2 = signal[i] - signal[i+1]
        if delta1 * delta2 > 0:
            ssc += 1
    ssc /= len(signal)  # 归一化
    
    return mav, zc, wl, ssc

def extract_MSA_features(signal, ar_order=4):
    """
    提取MSA特征（MAV/SSC/AR系数）
    输入：
        signal: sEMG信号（1D数组）
        ar_order: 自回归模型阶数（默认4）
    返回：MAV, SSC, AR_coeffs（数组）
    """
    # MAV特征
    mav = np.mean(np.abs(signal))
    
    # SSC特征（复用TD中的计算）
    ssc = 0
    for i in range(1, len(signal)-1):
        delta1 = signal[i] - signal[i-1]
        delta2 = signal[i] - signal[i+1]
        if delta1 * delta2 > 0:
            ssc += 1
    ssc /= len(signal)
    
    # AR系数（使用Yule-Walker方法）
    N = len(signal)
    r = np.correlate(signal, signal, mode='full') / N
    r = r[N-1:N+ar_order-1]  # 取前ar_order+1个自相关值
    
    R = toeplitz(r[:ar_order])
    b = r[1:ar_order+1]
    ar_coeffs = np.linalg.solve(R, b)
    
    # 过零率 ZC
    zc = np.sum(np.diff(np.sign(signal)) != 0) / len(signal)
    
    return mav, ssc, ar_coeffs, zc