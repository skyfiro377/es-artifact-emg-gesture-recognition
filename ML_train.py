"""
EMG手势分类统一框架
包含：LDA, KNN, SVM, RF, MLP 五种算法
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, balanced_accuracy_score, cohen_kappa_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from process.filter.adaptive_filter import AdaptiveFilter, main_processing_loop
from process.filter.comb_filter import CombFilter
from process.filter.advanced_filters import (
    deep_filter_denoise_multichannel,
    wavelet_denoise_multichannel,
    bss_ica_artifact_removal,
)
import os
import sys
import subprocess
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
from dataloaders.processes import *
from yacs.config import CfgNode as CN
from process.feature_utils import *
import argparse  # 用于解析命令行参数
import time
import random  # Python中的随机数生成器
import glob
from tensorboardX import SummaryWriter  # 用于创建TensorBoard日志的工具
import seaborn as sns
# # 运行单个模型（SVM）
# python main.py --model_names SVM --features TD --filters highpass

# # 运行多个模型并保存结果
# python main.py --model_names SVM,RF,MLP --features MSA --yaml Nina_db5_200


parser = argparse.ArgumentParser() # 导入argparse模块，用于解析命令行参数
parser.add_argument("--model_names", type=str, default="KNN") # 添加命令行参数，指定模型名称，默认为"resnet18"
parser.add_argument("--yaml", type=str, default='Nina_db5_200_stim') # 设置配置文件
parser.add_argument("--features", type=str, default='MAV') # 设置配置文件
parser.add_argument("--seed", type=int, default=21) # 指定随机种子，默认为21
parser.add_argument("--fesfs", type=int, default=40) #刺激频率，默认40
parser.add_argument("--amp", type=int, default=100) #刺激幅值百分比，默认100
parser.add_argument("--filters", type=str, default=None) #高低通滤波预处理，默认None
parser.add_argument("--stim", type=str, default='stim') #伪影消除方法，默认stim(no filter)
parser.add_argument("--suc", type=str, default=None) #训练结果后缀，默认None
parser.add_argument("--wave_form", type=str, default='square') #刺激波形，默认为square
parser.add_argument("--shift_noise_std", type=float, default=0.05) # 分布偏移: 高斯噪声强度
parser.add_argument("--shift_scale_low", type=float, default=0.8) # 分布偏移: 幅值缩放下界
parser.add_argument("--shift_scale_high", type=float, default=1.2) # 分布偏移: 幅值缩放上界
parser.add_argument("--shift_dropout", type=float, default=0.1) # 分布偏移: 特征失活概率
parser.add_argument("--denoiser_lr", type=float, default=5e-4) # 深度滤波器训练学习率（仅dlfilter用于区分checkpoint）
parser.add_argument("--denoiser_epochs", type=int, default=100)
parser.add_argument("--denoiser_batch_size", type=int, default=256)
parser.add_argument("--denoiser_seg_len", type=int, default=200)
parser.add_argument("--denoiser_max_subjects", type=int, default=0, help="0表示全部subject")
parser.add_argument("--denoiser_force_retrain", action="store_true")
args = parser.parse_args()
file_seed=f'seed{args.seed}'

setcombine=''
if args.fesfs != None:
    setcombine += 'F'+str(args.fesfs)
if args.amp != None:
    setcombine += 'V'+str(args.amp)
if args.stim != None:
    setcombine += args.stim
if args.filters != None:
    setcombine += args.filters
if args.suc  != None:
    setcombine += args.suc
if args.wave_form !=None:
    setcombine += args.wave_form


def build_deep_denoiser_checkpoint_path(dataset_name, fesfs, amp, wave_form, denoiser_lr):
    wave_form = wave_form or "square"
    ckpt_dir = os.path.join("process", "filter", "checkpoints", str(dataset_name))
    ckpt_name = f"F{fesfs}_V{amp}_{wave_form}_DLR{denoiser_lr:g}.pth"
    return os.path.join(ckpt_dir, ckpt_name)


def get_sampling_rate(dataset_name):
    fs_dict = {
        "db1": 100,
        "db1stim": 100,
        "db2": 2000,
        "db2stim": 2000,
        "db5": 200,
        "db5stim": 200,
        "mydb": 200,
    }
    return fs_dict[dataset_name]


_denoiser_ready_cache = set()


def ensure_deep_denoiser_checkpoint(data_cfg, fesfs, amp, wave_form, denoiser_lr, force_retrain=False):
    if fesfs is None:
        raise ValueError("dlfilter 需要有效的 fesfs（命令行或 yaml 中提供）")
    dataset_name = str(data_cfg.dataset)
    ckpt_path = build_deep_denoiser_checkpoint_path(dataset_name, fesfs, amp, wave_form, denoiser_lr)
    if ckpt_path in _denoiser_ready_cache:
        return ckpt_path
    if os.path.exists(ckpt_path) and not force_retrain:
        _denoiser_ready_cache.add(ckpt_path)
        return ckpt_path

    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    fs = get_sampling_rate(dataset_name)

    if data_cfg.loader.endswith("filter"):
        pair_mode = "pseudo_clean"
        uplimit = 0
        downlimit=0
    else:
        uplimit = data_cfg.uplimit
        downlimit = data_cfg.downlimit
        pair_mode = "synthetic"

    denoiser_cmd = [
        sys.executable,
        "-u",
        os.path.join(PROJECT_ROOT, "process", "filter", "train_deep_denoiser.py"),
        "--root_path", str(data_cfg.root_path),
        "--fs", str(fs),
        "--fes_freq", str(fesfs),
        "--amp_percent", str(amp),
        "--uplimit", str(uplimit),
        "--downlimit", str(downlimit),
        "--wave_form", str(wave_form or "square"),
        "--epochs", str(args.denoiser_epochs),
        "--batch_size", str(args.denoiser_batch_size),
        "--seg_len", str(args.denoiser_seg_len),
        "--lr", str(denoiser_lr),
        "--max_subjects", str(args.denoiser_max_subjects),
        "--output", os.path.abspath(ckpt_path),
        "--pair_mode", pair_mode,
    ]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    print(f"[dlfilter] 训练深度滤波器: {os.path.abspath(ckpt_path)}")
    subprocess.run(denoiser_cmd, check=True, cwd=PROJECT_ROOT, env=env)
    _denoiser_ready_cache.add(ckpt_path)
    return ckpt_path

# ====================
# 特征工程优化
# ====================
class FeatureExtractor:
    """模块化特征提取器"""
    def __init__(self, feature_type='TD'):
        self.feature_type = feature_type
        
    def extract(self, ch_data):
        if self.feature_type == 'MAV':
            return [MAV(ch_data)]
        elif self.feature_type == 'RMS':
            return [RMS(ch_data)]
        elif self.feature_type == 'TD':
            return list(extract_TD_features(ch_data))
        elif self.feature_type == 'MSA':
            return list(extract_MSA_features(ch_data))
        else:
            raise ValueError(f"Unsupported feature type: {self.feature_type}")

def extract_features(window_data, feature_extractor):
    """优化后的特征提取"""
    features = []
    for channel in range(window_data.shape[1]):
        ch_data = window_data[:, channel]
        features.extend(feature_extractor.extract(ch_data))
    return np.array(features)

# ====================
# 数据导入与预处理
# ====================
def get_ml_dataset(cfg, path_s):
    """生成机器学习格式数据集"""
    filters=args.filters
    amp=args.amp
    fesori=None
    if hasattr(cfg,'fesfs'):
        if cfg.fesfs:
            fesori=cfg.fesfs
            fesfs=None
    else:
        fesfs=args.fesfs
    stim=args.stim
    seq_lens = cfg.seq_lens
    step = cfg.step
    wave_form=args.wave_form
    # 数据加载
    emgs = np.loadtxt(os.path.join(path_s, 'emg.txt'))[:, :cfg.channel]
    labels = np.loadtxt(os.path.join(path_s, 'restimulus.txt'))
    repetitions = np.loadtxt(os.path.join(path_s, 'rerepetition.txt'))
    fs_dict={
        'db1': 100,
        'db1stim':100,
        'db2': 2000,
        'db5': 200,
        'db5stim':200,
        'mydb': 200,
    }
    fs = fs_dict[cfg.dataset]
    actual_fesfs = fesori if fesori is not None else fesfs
    #添加电刺激
    if fesfs is not None:
        n_samples,chan = emgs.shape
        t = np.arange(n_samples) / fs
        uamp=cfg.uplimit*amp*0.01
        damp=cfg.downlimit*amp*0.01
        artifact_signal = generate_artifact(fs, t, fesfs, uamp,damp, 1,wave_form)
        artifact_to_add = artifact_signal * (labels != 0).astype(float)
        print(fs,fesfs,uamp,damp,wave_form)
    if stim is not None:
        signals = np.zeros_like(emgs)
        if fesori:
            comb_filter = CombFilter(fes_freq=fesori, Fs=fs, a=-1)
        else:
            comb_filter = CombFilter(fes_freq=fesfs, Fs=fs, a=-1)
        adapt_filter = AdaptiveFilter(M=6, N=40)
        for ch in range(emgs.shape[1]):
            raw_emg = emgs[:, ch]
            # 只在运动期间添加电刺激
            if fesfs is not None:
                combined_signal = raw_emg + artifact_to_add
                # 添加上下限限制
                combined_signal = np.clip(combined_signal, -cfg.downlimit, cfg.uplimit)
            else:
                combined_signal = raw_emg
            if stim == 'comb':
                signals[:, ch] = comb_filter.process_signal(combined_signal)
            elif stim == 'adapt':
                signals[:, ch] = adapt_filter.process_signal(combined_signal)
            elif stim == 'comb_adapt':
                signals[:, ch] = adapt_filter.process_signal(comb_filter.process_signal(combined_signal))
            else:
                signals[:, ch] = combined_signal
        emgs=signals
        if stim == 'dlfilter':
            ckpt = ensure_deep_denoiser_checkpoint(
                cfg, actual_fesfs, amp, wave_form, args.denoiser_lr, force_retrain=args.denoiser_force_retrain
            )
            emgs = deep_filter_denoise_multichannel(emgs, checkpoint_path=ckpt)
        elif stim == 'wavelet':
            emgs = wavelet_denoise_multichannel(emgs, wavelet='db4', level=4, threshold_scale=1.0)
        elif stim == 'bss_ica':
            emgs = bss_ica_artifact_removal(emgs, fs=fs, fes_freq=actual_fesfs, attenuation=0.25, random_state=21)
        elif stim == 'wavelet+bss_ica':
            emgs = wavelet_denoise_multichannel(emgs, wavelet='db4', level=4, threshold_scale=1.0)
            emgs = bss_ica_artifact_removal(emgs, fs=fs, fes_freq=actual_fesfs, attenuation=0.25, random_state=21)
        # plt.figure(figsize=(12, 6))
        # for ch in range(emgs.shape[1]):
        #     plt.plot(emgs[:10000,ch], label=f'Channel {ch+1}')

        # plt.title('EMG Signals')
        # plt.xlabel('Time Points')
        # plt.ylabel('Amplitude')
        # plt.legend()
        # plt.tight_layout()
        
        # output_path = "./result/emgs_visualization.png"
        # os.makedirs(os.path.dirname(output_path), exist_ok=True)
        # plt.savefig(output_path)
        # plt.close()
        # print(f"EMG signals visualization saved to {output_path}")
        
        
    plus=0
    # 滤波处理
    if filters == 'highpass':
        emgs = highpass5th10hz(fs, emgs)
    elif filters == 'lowpass':
        emgs = lowpass1st1hz(fs, emgs)
    if cfg.dataset == 'db1':
        plus=13
        
    
    # 特征提取与窗口分割
    X = []
    y = []
    groups = []  # 用于分组交叉验证
    length_dots = len(labels)
    for seq_len in seq_lens:
        for idx in range(0, length_dots - length_dots%seq_len - seq_len + 1, step):
            end_idx = idx + seq_len
            
            # 去除过渡段与休息段
            if np.any(labels[idx:end_idx] > plus) and np.any(labels[idx:end_idx] < 18+plus):
                if np.all(labels[idx:end_idx] == labels[idx]):
                    window_data = emgs[idx:end_idx]
                    feature_extractor = FeatureExtractor(args.features)  # 创建特征提取器实例
                    features = extract_features(window_data, feature_extractor)
                    
                    X.append(features)
                    y.append(labels[idx])
                    groups.append(repetitions[idx])
    
    # 转换为numpy数组
    X = np.array(X)
    y = np.array(y).astype(int)
    
    # 数据集划分（保持原始划分逻辑）
    train_mask = np.isin(groups, [2,5,7])  # 假设2,5,7为验证集
    X_train, X_val = X[~train_mask], X[train_mask]
    y_train, y_val = y[~train_mask], y[train_mask]
    
    
    return X_train, X_val, y_train, y_val
            # , (train_df, val_df), scaler

# ====================
# 模型管理
# ====================
MODEL_CONFIG = {
    'LDA': {
        'class': LinearDiscriminantAnalysis,
        'params': {'solver': 'svd'},
        'requires_scaling': True
    },
    'KNN': {
        'class': KNeighborsClassifier,
        'params': {'n_neighbors': 5},
        'requires_scaling': True
    },
    'SVM': {
        'class': SVC,
        'params': {'kernel': 'rbf', 'C': 1.0, 'probability': True},
        'requires_scaling': True
    },
    'RF': {
        'class': RandomForestClassifier,
        'params': {'n_estimators': 100},
        'requires_scaling': False
    },
    'MLP': {
        'class': MLPClassifier,
        'params': {'hidden_layer_sizes': (64,), 'max_iter': 1000},
        'requires_scaling': True
    }
}

class EMGClassifier:
    """增强的模型管理类"""
    def __init__(self, model_name, feature_type='TD'):
        self.model_name = model_name
        self.config = MODEL_CONFIG[model_name]
        self.feature_extractor = FeatureExtractor(feature_type)
        self.pipeline = self._build_pipeline()
        
    def _build_pipeline(self):
        steps = []
        if self.config['requires_scaling']:
            steps.append(('scaler', StandardScaler()))
        steps.append(('classifier', self.config['class'](**self.config['params'])))
        return Pipeline(steps)
    
    def train(self, X, y):
        self.pipeline.fit(X, y)
        
    def evaluate(self, X, y):
        start_time = time.time()
        pred = self.pipeline.predict(X)
        end_time = time.time()
        avg_inference_time = (end_time - start_time) * 1000.0 / max(len(X), 1)  # ms/sample
        throughput = 1000.0 / max(avg_inference_time, 1e-9)
        return {
            'accuracy': accuracy_score(y, pred),
            'f1_macro': f1_score(y, pred, average='macro'),
            'f1_weighted': f1_score(y, pred, average='weighted'),
            'balanced_acc': balanced_accuracy_score(y, pred),
            'kappa': cohen_kappa_score(y, pred),
            'cm': confusion_matrix(y, pred),
            'y_pred': pred,
            'inference_time': avg_inference_time,
            'throughput': throughput,
        }
    
    def cross_validate(self, X, y, cv=5):
        skf = StratifiedKFold(n_splits=cv)
        scores = cross_val_score(
            self.pipeline, X, y, 
            cv=skf, scoring='accuracy'
        )
        return scores
    def predict(self, X):
        return self.pipeline.predict(X)  # 自动应用相同标准化

# ====================
# 评估可视化
# ====================
def plot_enhanced_results(results,tb_path):
    """增强的可视化输出"""
    plt.figure(figsize=(18, 6))
    
    # 准确率比较
    plt.subplot(131)
    bars = plt.bar(results.keys(), [v['accuracy'] for v in results.values()])
    plt.title('Classification Accuracy', fontsize=12)
    plt.ylim(0, 1)
    add_value_labels(bars)
    
    # F1分数比较
    plt.subplot(132)
    bars = plt.bar(results.keys(), [v['f1_macro'] for v in results.values()])
    plt.title('Macro F1 Score', fontsize=12)
    plt.ylim(0, 1)
    add_value_labels(bars)
    
    # 交叉验证结果
    plt.subplot(133)
    for model_name, scores in results.items():
        plt.plot(scores, label=model_name, marker='o')
    plt.title('Cross Validation Scores', fontsize=12)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f"{tb_path}/classification_results.png", dpi=300)
    # plt.show()

def add_value_labels(bars):
    """在柱状图上添加数值标签"""
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.3f}',
                 ha='center', va='bottom')
        
def seed_torch(seed=21):
    # 设置随机数生成器的种子，确保实验的可重复性
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def apply_distribution_shift(X, noise_std=0.05, scale_low=0.8, scale_high=1.2, drop_prob=0.1):
    """模拟测试分布偏移：幅值变化 + 加噪 + 随机特征失活。"""
    X_shift = X.copy().astype(np.float32)
    scales = np.random.uniform(scale_low, scale_high, size=(X_shift.shape[0], 1)).astype(np.float32)
    X_shift *= scales
    if noise_std > 0:
        X_shift += np.random.normal(0.0, noise_std, size=X_shift.shape).astype(np.float32)
    if drop_prob > 0:
        mask = (np.random.rand(*X_shift.shape) > drop_prob).astype(np.float32)
        X_shift *= mask
    return X_shift


def estimate_ml_model_complexity(classifier):
    """估计传统ML模型参数量与近似运算量。"""
    model = classifier.pipeline.named_steps['classifier']
    params = 0
    complexity_ops = 0
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        params += coef.size
        complexity_ops += coef.size
    if hasattr(model, "intercept_"):
        params += np.asarray(model.intercept_).size
    if hasattr(model, "support_vectors_"):
        sv = np.asarray(model.support_vectors_)
        params += sv.size
        complexity_ops += sv.size
    if hasattr(model, "tree_"):
        params += int(model.tree_.node_count)
        complexity_ops += int(model.tree_.node_count)
    if hasattr(model, "estimators_"):
        params += len(model.estimators_)
        complexity_ops += len(model.estimators_)
    if hasattr(model, "coefs_"):  # MLP
        for w in model.coefs_:
            params += np.asarray(w).size
            complexity_ops += np.asarray(w).size
    if hasattr(model, "intercepts_"):  # MLP
        for b in model.intercepts_:
            params += np.asarray(b).size
    return int(params), int(complexity_ops)


def format_metric_summary(metrics):
    return (
        "acc:{accuracy:.4f} f1_macro:{f1_macro:.4f} balAcc:{balanced_acc:.4f} "
        "kappa:{kappa:.4f} shiftAcc:{shift_acc:.4f} robustDrop:{robustness_drop:.4f} "
        "robustRatio:{robustness_ratio:.4f} latency:{inference_time:.4f}ms/sample "
        "throughput:{throughput:.2f}sample/s params:{params} complexity_ops:{complexity_ops} "
        "cv_mean:{cv_mean:.4f}"
    ).format(**metrics)
        
def process_subject(args_tuple):
    starttime=time.time()
    
    dataCfg, subject_id, args, current_time = args_tuple
    seed_torch(seed=args.seed)
    
    paths_s = glob.glob(os.path.join(dataCfg.root_path, subject_id))
    
    X_train, X_test, y_train, y_test = get_ml_dataset(dataCfg,paths_s[0])
    print(f'读取数据集 {subject_id} 成功...')
    readttime=time.time()
    model_name = args.model_names
    print(f"\n{'='*40}")
    print(f" 正在训练 {model_name}...")
    print(f"{'='*40}")
    
    classifier = EMGClassifier(model_name, args.features)
    
    # 交叉验证
    cv_scores = classifier.cross_validate(X_train, y_train)
    crosstime=time.time()
    # 最终训练
    classifier.train(X_train, y_train)
    traintime=time.time()
    metrics = classifier.evaluate(X_test, y_test)
    X_shift = apply_distribution_shift(
        X_test,
        noise_std=args.shift_noise_std,
        scale_low=args.shift_scale_low,
        scale_high=args.shift_scale_high,
        drop_prob=args.shift_dropout,
    )
    shift_metrics = classifier.evaluate(X_shift, y_test)
    params, complexity_ops = estimate_ml_model_complexity(classifier)
    cv_mean = float(np.mean(cv_scores))
    results = {
        'accuracy': metrics['accuracy'],
        'f1_macro': metrics['f1_macro'],
        'cv_scores': cv_scores,
        'cv_mean': cv_mean,
        'balanced_acc': metrics['balanced_acc'],
        'kappa': metrics['kappa'],
        'shift_acc': shift_metrics['accuracy'],
        'robustness_drop': metrics['accuracy'] - shift_metrics['accuracy'],
        'robustness_ratio': shift_metrics['accuracy'] / max(metrics['accuracy'], 1e-9),
        'inference_time': metrics['inference_time'],
        'throughput': metrics['throughput'],
        'params': params,
        'complexity_ops': complexity_ops,
    }
    if setcombine  != '':
        exp_path = "./report/ML/{}/{}/{}/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml,args.features,setcombine, subject_id, file_seed)  # 创建实验结果文件夹的路径
        tb_path = "runs/ML/{}/{}/{}/{}/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml,args.features,setcombine,subject_id, file_seed, current_time)# 创建 TensorBoard 日志目录路径
    else:
        exp_path = "./report/ML/{}/{}/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml,args.features, subject_id, file_seed)
        tb_path = "runs/ML/{}/{}/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml,args.features, subject_id, file_seed, current_time)
    os.makedirs(exp_path, exist_ok=True)
    tb_writer = SummaryWriter(log_dir=tb_path)
     # 定义数据
    params_str = ", ".join(f"{k}={v}" for k, v in MODEL_CONFIG[model_name]['params'].items())
    data = f"model:{model_name} dataset:{dataCfg.dataset} seed:{args.seed} params:{params_str}"
    
    with open("{}/output.txt".format(exp_path), "w", encoding="utf-8") as file:
        file.write(data)
        file.write(f"\n{model_name} 评估结果:\n")
        file.write(f"{format_metric_summary(results)}\n")
        file.write(f"交叉验证分数: {cv_scores}\n")
        file.write(f"交叉验证标准差: {np.std(cv_scores):.4f}\n")
        file.write(f"耗时: readtime:{readttime-starttime:.4f} crosstime:{crosstime-readttime:.4f} traintime:{traintime-crosstime:.4f}")
    # 打开文件并写入数据
    with open("{}/output.txt".format(tb_path), "w", encoding="utf-8") as file:
        file.write(data)
        file.write(f"\n{model_name} 评估结果:\n")
        file.write(f"{format_metric_summary(results)}\n")
        file.write(f"交叉验证分数: {cv_scores}\n")
        file.write(f"交叉验证标准差: {np.std(cv_scores):.4f}\n")
        file.write(f"耗时: readtime:{readttime-starttime:.4f} crosstime:{crosstime-readttime:.4f} traintime:{traintime-crosstime:.4f}")
    print(f"\n{model_name} 评估结果:")
    print(format_metric_summary(results))
    print(f"交叉验证平均分: {np.mean(cv_scores):.4f} (±{np.std(cv_scores):.4f})")
    # plot_enhanced_results(results,tb_path)
    # pd.DataFrame(results).to_csv(f'classification_results_{current_time}.csv')
    # 绘制混淆矩阵
    try:
        cm = metrics['cm'].astype('float') / metrics['cm'].sum(axis=1)[:, np.newaxis]
        # plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='.2f', cmap=plt.cm.Blues, xticklabels=dataCfg.num_classes, yticklabels=dataCfg.num_classes)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(f"{tb_path}/Confusion_Matrix.png", dpi=300)
        # plt.show()
    except Exception as e:
        print(f"绘制混淆矩阵时发生错误: {e}")
    
    return subject_id, results
    
# ====================
# 主流程
# ====================
if __name__ == "__main__":
    # 生成模拟数据
    current_time = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    
    # 创建数据集和数据加载器
    with open(f'./dataloaders/cfgs/{args.yaml}.yaml') as cfg_file:
        cfg = CN.load_cfg(cfg_file)
        print('读取设置文件成功...')
    
    dataCfg = cfg['DatasetConfig']
    
    subjects = [f"{dataCfg.subject_form}{i}" for i in range(1, dataCfg.subject_num+1)]
    params = [(dataCfg, subj, args, current_time) for subj in subjects]
    
    resultss = [process_subject(param) for param in params]
    
    if setcombine  != '':
        result_path = "./report/ML/{}/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml,args.features,setcombine)  # 创建实验结果文件夹的路径
    else:
        result_path = "./report/ML/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml,args.features)  # 创建实验结果文件夹的路径
    os.makedirs(result_path, exist_ok=True)
    fb_path = os.path.join(result_path, "avrg_{}_{}.txt".format(args.model_names,current_time))
    with open(fb_path, "w") as fb:
        metric_keys = [
            'accuracy', 'f1_macro', 'balanced_acc', 'kappa', 'shift_acc',
            'robustness_drop', 'robustness_ratio', 'inference_time',
            'throughput', 'params', 'complexity_ops', 'cv_mean'
        ]
        metric_totals = {k: 0.0 for k in metric_keys}
        for subject_id, results in resultss:
            fb.write(f"{subject_id} {format_metric_summary(results)} cv_scores:{results['cv_scores']}\n")
            for k in metric_keys:
                metric_totals[k] += results[k]
        
        metric_means = {k: metric_totals[k] / len(resultss) for k in metric_keys}
        average_accuracy = metric_means['accuracy']
        fb.write(f"Across all subjects, Average metrics: {format_metric_summary(metric_means)}\n")
        params_str = ", ".join(f"{k}={v}" for k, v in MODEL_CONFIG[args.model_names]['params'].items())
        data = f"model:{args.model_names} dataset:{dataCfg.dataset} seed:{args.seed} params:{params_str}"
        fb.write(data)
    print(f"所有subject处理完成, 平均精度: {average_accuracy:.4f}")
