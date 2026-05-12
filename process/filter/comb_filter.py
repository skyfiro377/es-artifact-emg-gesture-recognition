import numpy as np
from collections import deque
class CombFilter:
    def __init__(self, fes_freq=40, Fs=200, a=-1):
        self.K = round(Fs / fes_freq)  # 计算滤波器阶数
        self.a = a
        self.u_mem = deque(maxlen=self.K)    # 初始化记忆数组
        
    def process_sample(self, u):
        """处理单个样本（与Simulink样本流模式一致）"""
        if not self.u_mem:  # 队列为空时直接返回
            y = u
        else:
            y = u + self.a * self.u_mem[0]
        self.u_mem.append(u)
        return y
    
    def process_signal(self, signal):
        """批量处理整个信号"""
        return np.array([self.process_sample(x) for x in signal])