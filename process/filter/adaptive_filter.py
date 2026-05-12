import numpy as np
from scipy.linalg import lu_factor, lu_solve,sqrtm
import logging
from pathlib import Path
import pandas as pd
from process.filter.LU import lu_inverse
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
# 日志写到模块目录，避免 cwd 为 /home 时相对路径落到 /home/signal_processing.log 无写权限
_log_path = Path(__file__).resolve().parent / "signal_processing.log"
_log_handlers = []
try:
    _log_handlers.append(logging.FileHandler(_log_path, encoding="utf-8"))
except OSError:
    _log_handlers.append(logging.StreamHandler())
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=_log_handlers,
)

class SimulinkBuffer:
    """精确模拟Simulink Buffer模块"""
    def __init__(self, frame_length=10, overlap=0):
        """
        Args:
            frame_length: 每帧样本数 (Simulink的Buffer Size)
            overlap: 重叠样本数 (Simulink的Overlap)
        """
        self.frame_length = frame_length
        self.overlap = overlap
        self.buffer = np.zeros(frame_length)
        self.pointer = 0
        self._validate_params()

    def _validate_params(self):
        if self.overlap >= self.frame_length:
            raise ValueError("重叠样本数必须小于帧长度")

    def process(self, sample):
        """处理单个样本，返回完整帧或None"""
        self.buffer[self.pointer] = sample
        self.pointer += 1

        if self.pointer >= self.frame_length:
            output = self.buffer.copy()
            
            if self.overlap > 0:
                # 保留重叠部分
                self.buffer[:self.overlap] = self.buffer[-self.overlap:]
                self.pointer = self.overlap
            else:
                self.pointer = 0
                
            return output
        return None

class AdaptiveFilter:
    """优化后的自适应滤波类，支持实时单样本处理和批量处理"""
    def __init__(self, M=6, N=40):
        """
        Args:
            M: 历史帧数量 (论文公式中的M)
            N: 每帧长度 (应为采样率/刺激频率的整数倍)
        """
        self.M = M
        self.N = N
        
        #初始化内存
        self.frms_mem = np.zeros((M, N))  # 历史帧存储 (M×N)
        self.phi_mem = np.zeros((M, M))   # 自相关矩阵
        self.sample_buffer = []           # 实时样本缓冲
        self.last_output = 0.0            # 最后一个输出值（用于实时模式）
        # 状态标志
        self.initialized = False          # 是否完成初始化
        
        self.buffer = np.zeros(N*2)  # 双倍长度环形缓冲
        self.buffer_ptr = 0

    def reset(self):
        """重置滤波器状态"""
        self.frms_mem.fill(0)
        self.phi_mem.fill(0)
        self.sample_buffer = []
        self.last_output = 0.0
        self.initialized = False
        
    def _process_frame(self, x, freshPhi=True ,fastmode=False):
        """处理单帧数据
        Args:
            x: 输入帧 (1D数组)
            freshPhi: 是否完全重新计算phi矩阵
        Returns:
            phi, theta, frms: 参见论文公式
        """
        xT = x.T
        
        # 计算phi矩阵
        if freshPhi:
            phi = self.frms_mem @ self.frms_mem.T
        else:
            self.phi_mem[1:, 1:] = self.phi_mem[:-1, :-1]
            self.phi_mem[0, :] = self.frms_mem[0, :] @ self.frms_mem.T
            self.phi_mem[:, 0] = self.phi_mem[0, :].T
            phi = self.phi_mem

        # 计算theta
        theta = (xT @ self.frms_mem.T).T
        
        # 更新帧内存
        self.frms_mem[1:,:] = self.frms_mem[:-1,:]
        self.frms_mem[0,:] = xT
        
        # 计算输出
        try:
            inv_phi = np.linalg.pinv(phi + 1e-6 * np.eye(self.M))  # 正则化
            b = inv_phi @ theta
            y = x - (b.T @ self.frms_mem).T
            if fastmode:
                norm_factor = 1+np.sum(b)#快速模式
            else:
                norm_factor = np.sqrt(1 + np.sum(np.square(b)))#精确模式

            return y / norm_factor
        except:
            return np.zeros_like(x)
        
    def process_sample(self, sample):
        """
        实时单样本处理模式
        Args:
            sample: 单个EMG样本值
        Returns:
            滤波后的样本值
        """
        # 更新环形缓冲
        self.buffer[self.buffer_ptr % len(self.buffer)] = sample
        self.buffer_ptr += 1
        
        # 当积累足够数据时
        if self.buffer_ptr >= self.N:
            # 使用滑动窗口获取最新N个样本（零拷贝）
            frame = sliding_window_view(self.buffer, self.N)[-1]
            output_frame = self._process_frame(frame)
            
            # 更新最后输出（取帧的最后一个样本）
            self.last_output = output_frame[-1]
        return self.last_output
    
    def process_signal(self, signal):
        """
        批量处理模式（兼容原始接口）
        Args:
            signal: 1D数组或列表
        Returns:
            滤波后的信号（1D数组）
        """
        signal = np.asarray(signal)
            
        # 初始化输出
        output = np.zeros_like(signal)
        self.reset()
        
        # 分段处理
        for i in range(0, len(signal), self.N):
            frame = signal[i:i+self.N]
            lens=self.N
            if len(frame) < self.N:
                # 最后不足一帧的部分用零填充
                lens=len(frame)
                frame = np.pad(frame, (0, self.N - len(frame)), 'constant')
            
            # 处理帧并保存输出
            output_frame = self._process_frame(frame)
            output[i:i+lens] = output_frame[:lens]
        
        return output
    


class SimulinkUnbuffer:
    """精确模拟Simulink Unbuffer模块"""
    def __init__(self, initial_condition=0.0):
        self.initial_condition = initial_condition
        self.is_first_step = True

    def process(self, frame):
        """解缓冲单帧数据
        Args:
            frame: 输入帧 (1D或2D数组)
        Returns:
            解缓冲后的样本列表
        """
        frame = np.atleast_1d(frame)
        if self.is_first_step:
            self.is_first_step = False
            return [self.initial_condition] * len(frame)
        return list(frame)

def norm_helper(b):
    """计算归一化因子 (论文中的‖θ‖)"""
    return np.sqrt(1 + np.sum(np.square(b)))

def main_processing_loop(data, inputN=40):
    """主处理流程 (模拟Simulink模型行为)"""
    # 初始化模块
    buffer = SimulinkBuffer(frame_length=inputN, overlap=0)
    filter = AdaptiveFilter(M=6, N=inputN)
    unbuffer = SimulinkUnbuffer(initial_condition=0)
    

    # 处理每个样本
    processed_samples = []
    for sample in data:
        frame = buffer.process(sample)
        if frame is None:
            continue

        try:
            phi, theta, frms = filter.process(frame)
            inv_phi = lu_inverse(phi)
            
            y = frame - ((inv_phi @ theta).T @ frms).T
            y_hat = y / norm_helper(inv_phi @ theta)
            
            # 解缓冲输出
            for sample_out in unbuffer.process(y_hat):
                if np.any(np.isnan(sample_out)):
                    processed_samples.append(0.0)  # 非标量或NaN转为0
                else:
                    processed_samples.append(float(sample_out))
                
        except Exception as e:
            logging.error(f"处理异常: {str(e)}")
            break

    return np.array(processed_samples)

if __name__ == "__main__":
    data = pd.read_csv('纯刺激.csv')['Ch1']
    output = main_processing_loop(data)
    np.savetxt('processed_output.csv', output, delimiter=',')
    logging.info("处理完成，结果已保存")
    

    # 结果可视化
    plt.figure(figsize=(12, 12))

    # 时域信号比较
    plt.subplot(211)
    plt.plot(output, alpha=0.6, label='Noisy EMG')
    plt.legend()
    plt.title('processed Signals')
    
    plt.subplot(212)
    plt.plot(data['Ch1'], alpha=0.6, label='Noisy EMG')
    plt.legend()
    plt.title('Original Signals')
    plt.tight_layout()
    plt.show()