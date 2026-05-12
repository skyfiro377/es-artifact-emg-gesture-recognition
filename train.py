import os  # Python中的操作系统相关功能
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys
import argparse  # 用于解析命令行参数
import subprocess

# 必须在 import torch 之前解析并设置 CUDA_VISIBLE_DEVICES，否则选卡不生效
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--gpu_id", type=int, default=0, help="物理 GPU 编号，例如 0 或 1")
_pre_args, _ = _pre_parser.parse_known_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(_pre_args.gpu_id)

import torch
from yacs.config import CfgNode as CN
import torch.optim as optim  # PyTorch中的优化器
from torch.utils.data import DataLoader,Dataset  # PyTorch中用于加载数据的工具
from tqdm import tqdm  # 用于在循环中显示进度条
from torch.optim.lr_scheduler import CosineAnnealingLR  # 余弦退火学习率调度器
import torch.nn.functional as F  # PyTorch中的函数库
from tensorboardX import SummaryWriter  # 用于创建TensorBoard日志的工具
from utils import AverageMeter, accuracy  # 自定义工具模块，用于计算模型的平均值和准确度
from alg import model_dict  
from dataloaders import *
import numpy as np  # NumPy库，用于数值计算
import time  # Python中的时间相关功能
import random  # Python中的随机数生成器
from process.hunxiao import draw_confusion_matrix
from multiprocessing import Pool
import itertools
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score

parser = argparse.ArgumentParser() # 导入argparse模块，用于解析命令行参数
parser.add_argument("--model_names", type=str, default="CNN4M") # 添加命令行参数，指定模型名称，默认为"resnet18"
parser.add_argument("--epoch", type=int, default=10) #  指定训练轮次数，默认为20
parser.add_argument("--lr", type=float, default=0.005) #  指定学习率，默认为0.01
parser.add_argument("--yaml", type=str, default='Nina_db5_200') # 设置配置文件
parser.add_argument("--momentum", type=float, default=0.9)  # 优化器的动量，默认为 0.9
parser.add_argument("--weight_decay", type=float, default=1e-4)  # 权重衰减（正则化项），默认为 5e-4
parser.add_argument("--seed", type=int, default=21) # 指定随机种子，默认为21
parser.add_argument("--print_freq", type=int, default=1)  # 打印训练信息的频率，默认为 1（每个轮次打印一次）
parser.add_argument("--loader_workers", type=int, default=8) #数据加载器的进程数，默认为8
parser.add_argument("--train_workers", type=int, default=0) #训练的进程数，默认为0
parser.add_argument("--fesfs", type=int, default=None) #电刺激的频率，默认为None
parser.add_argument("--amp", type=int, default=None) #电刺激的强度百分比，默认为None
parser.add_argument("--filters", type=str, default=None) #后置基础滤波类型，默认为None
parser.add_argument("--stim", type=str, default=None) #电刺激滤波器的类型，默认为None
parser.add_argument("--suc", type=str, default=None) #记录文件的后缀，默认为None
parser.add_argument("--wave_form", type=str, default=None) #施加刺激的波形，默认为None
parser.add_argument("--shift_noise_std", type=float, default=0.05) # 分布偏移: 高斯噪声强度
parser.add_argument("--shift_scale_low", type=float, default=0.8) # 分布偏移: 幅值缩放下界
parser.add_argument("--shift_scale_high", type=float, default=1.2) # 分布偏移: 幅值缩放上界
parser.add_argument("--shift_dropout", type=float, default=0.1) # 分布偏移: 随机通道失活概率
parser.add_argument("--gpu_id", type=int, default=_pre_args.gpu_id, help="物理 GPU 编号，例如 0 或 1")
parser.add_argument("--denoiser_lr", type=float, default=5e-4, help="深度滤波器训练学习率（仅dlfilter用于区分checkpoint）")
parser.add_argument("--denoiser_epochs", type=int, default=100, help="深度滤波器训练轮数")
parser.add_argument("--denoiser_batch_size", type=int, default=256, help="深度滤波器训练批大小")
parser.add_argument("--denoiser_seg_len", type=int, default=200, help="深度滤波器训练片段长度")
parser.add_argument("--denoiser_max_subjects", type=int, default=0, help="深度滤波器训练最多使用多少个subject，0表示全部")
parser.add_argument("--denoiser_force_retrain", action="store_true", help="强制重新训练深度滤波器")
 # python train.py --modele_names LSTM --lr 0.001 --epoch 100
 # python train.py --lr 0.1
 # tensorboard --logdir=\runs\YOUR DATASET\CNN1D\seed21

args = parser.parse_args()
if args.loader_workers>0 and args.train_workers>0:
    sys.exit("在使用多进程训练时，请将数据加载器进程数置0。")
filename=f'lr{args.lr}_wd{args.weight_decay}_epoch{args.epoch}_momentum{args.momentum}'
file_seed=f'seed{args.seed}'
parser.add_argument("--exp_postfix", type=str, default=file_seed)  # 实验结果文件夹的后缀，默认为 "seed21"
parser.add_argument("--txt_name", type=str, default=filename)  # 文本文件名称，默认为 "lr0.01_wd5e-4"
args = parser.parse_args()

# if args.datanum==1:
#     h5_all = f'./h5/{args.dataset}/pic_all.h5'  # HDF5 文件路径
# else:
#     h5_train = f'./h5/{args.dataset}/pic_train.h5'  # HDF5 文件路径
#     h5_test = f'./h5/{args.dataset}/pic_test.h5'  # HDF5 文件路径

def seed_torch(seed=21):
    # 设置随机数生成器的种子，确保实验的可重复性
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

seed_torch(seed=args.seed)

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
if args.wave_form  != None:
    setcombine += args.wave_form


def build_deep_denoiser_checkpoint_path(dataset_name, fesfs, amp, wave_form, denoiser_lr):
    wave_form = wave_form or "square"
    ckpt_dir = os.path.join(PROJECT_ROOT, "process", "filter", "checkpoints", str(dataset_name))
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
    """若不存在对应深度滤波权重，则启动子进程训练，完成后设置 DEEP_DENOISER_CHECKPOINT。"""
    if fesfs is None:
        raise ValueError("dlfilter 需要有效的 fesfs（命令行或 yaml 中提供）")
    dataset_name = str(data_cfg.dataset)
    ckpt_path = build_deep_denoiser_checkpoint_path(dataset_name, fesfs, amp, wave_form, denoiser_lr)
    if ckpt_path in _denoiser_ready_cache:
        os.environ["DEEP_DENOISER_CHECKPOINT"] = ckpt_path
        return ckpt_path
    if os.path.exists(ckpt_path) and not force_retrain:
        os.environ["DEEP_DENOISER_CHECKPOINT"] = ckpt_path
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
        "--output", ckpt_path,
        "--pair_mode", pair_mode,
    ]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    print(f"[dlfilter] 训练深度滤波器: {ckpt_path}")
    subprocess.run(denoiser_cmd, check=True, cwd=PROJECT_ROOT, env=env)
    os.environ["DEEP_DENOISER_CHECKPOINT"] = ckpt_path
    _denoiser_ready_cache.add(ckpt_path)
    return ckpt_path

# train
def train_one_epoch(model, optimizer, train_loader):
    model.train()
    acc_recorder = AverageMeter()  # 用于记录精度的工具
    loss_recorder = AverageMeter()  # 用于记录损失的工具

    for (inputs, targets) in tqdm(train_loader, desc="train"): # 遍历训练数据加载器 train_loader 中的每个批次数据，使用 tqdm 包装以显示进度条。
        # for i, (inputs, targets) in enumerate(train_loader):
        if torch.cuda.is_available():  # 如果当前设备支持 CUDA 加速，则将输入数据和目标数据送到 GPU 上进行计算，设置 non_blocking=True 可以使数据异步加载，提高效率。
            inputs = inputs.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)

        out = model(inputs)
        loss = F.cross_entropy(out, targets)  # 计算损失（交叉熵损失）
        loss_recorder.update(loss.item(), n=inputs.size(0))  # 记录损失值 # 调用 update 方法，传入当前批次的损失值 loss.item() 和该批次的样本数量 inputs.size(0)。 # 这样做是为了根据样本数量加权计算损失的平均值，确保不同批次的损失贡献相等，而不受批次大小的影响。
        acc = accuracy(out, targets)[0]  # 计算精度
        acc_recorder.update(acc.item(), n=inputs.size(0))  # 记录精度值
        optimizer.zero_grad()  # 清零之前的梯度
        loss.backward()  # 反向传播，计算梯度
        optimizer.step()  # 更新模型参数

    losses = loss_recorder.avg  # 计算平均损失
    acces = acc_recorder.avg  # 计算平均精度

    return losses, acces  # 返回平均损失和平均精度

def compute_cls_metrics(y_true, y_pred):
    if len(y_true) == 0:
        return {"macro_f1": 0.0, "balanced_acc": 0.0, "kappa": 0.0}
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0,
        "balanced_acc": balanced_accuracy_score(y_true, y_pred) * 100.0,
        "kappa": cohen_kappa_score(y_true, y_pred) * 100.0,
    }


def apply_distribution_shift(img, noise_std=0.05, scale_low=0.8, scale_high=1.2, drop_prob=0.1):
    """模拟测试分布偏移：幅值变化 + 加噪 + 随机通道失活。"""
    shifted = img.clone()
    # 幅值变化
    scale = torch.empty((shifted.size(0), 1, 1, 1), device=shifted.device).uniform_(scale_low, scale_high)
    shifted = shifted * scale
    # 高斯噪声
    if noise_std > 0:
        shifted = shifted + torch.randn_like(shifted) * noise_std
    # 随机通道失活（按通道）
    if drop_prob > 0:
        channel_mask = (torch.rand((shifted.size(0), 1, 1, shifted.size(-1)), device=shifted.device) > drop_prob).float()
        shifted = shifted * channel_mask
    return shifted


def estimate_model_complexity(model, sample_input):
    """估算参数量与主要算子FLOPs（Conv/Linear）。"""
    params = sum(p.numel() for p in model.parameters())
    flops_counter = {"total": 0}
    hooks = []

    def conv_hook(module, inp, out):
        out_tensor = out if isinstance(out, torch.Tensor) else out[0]
        batch_size = out_tensor.shape[0]
        out_elements = out_tensor.numel() // batch_size
        kernel_ops = np.prod(module.kernel_size) * (module.in_channels / module.groups)
        bias_ops = 1 if module.bias is not None else 0
        flops_counter["total"] += int(batch_size * out_elements * (kernel_ops + bias_ops))

    def linear_hook(module, inp, out):
        batch_size = inp[0].shape[0]
        flops_counter["total"] += int(batch_size * module.in_features * module.out_features)

    for m in model.modules():
        if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d)):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    with torch.no_grad():
        _ = model(sample_input)

    for h in hooks:
        h.remove()

    return params, flops_counter["total"]


def evaluation(model, test_loader, shift=False):
    # 将模型设置为评估模式，不会进行参数更新
    model.eval()
    acc_recorder = AverageMeter()  # 初始化两个计量器，用于记录准确度和损失
    loss_recorder = AverageMeter()
    inference_time_sample_recorder = AverageMeter()  # 单样本推理时间(毫秒)
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for img, label in tqdm(test_loader, desc="Evaluating"):
            # for img, label in test_loader:   # 迭代测试数据加载器中的每个批次
            if torch.cuda.is_available():
                img = img.cuda()
                label = label.cuda()
            if shift:
                img = apply_distribution_shift(
                    img,
                    noise_std=args.shift_noise_std,
                    scale_low=args.shift_scale_low,
                    scale_high=args.shift_scale_high,
                    drop_prob=args.shift_dropout
                )

            start_time = time.time()  # 记录开始时间
            out = model(img)
            end_time = time.time()    # 记录结束时间
            
            batch_inference_time = (end_time - start_time) * 1000  # 批推理时间(毫秒)
            sample_inference_time = batch_inference_time / max(1, img.size(0))
            inference_time_sample_recorder.update(sample_inference_time, img.size(0))
            
            acc = accuracy(out, label)[0]  # 计算准确度和损失
            loss = F.cross_entropy(out, label) # 计算交叉熵损失
            acc_recorder.update(acc.item(), img.size(0))  # 更新准确率记录器，记录当前批次的准确率  img.size(0)表示批次中的样本数量
            loss_recorder.update(loss.item(), img.size(0))  # 更新损失记录器，记录当前批次的损失
            y_true.extend(label.cpu().numpy().tolist())
            y_pred.extend(torch.argmax(out, dim=1).cpu().numpy().tolist())
    losses = loss_recorder.avg # 计算所有批次的平均损失
    acces = acc_recorder.avg # 计算所有批次的平均准确率
    avg_inference_time = inference_time_sample_recorder.avg  # 单样本平均推理时间(毫秒)
    throughput = 1000.0 / max(avg_inference_time, 1e-9)  # 样本/秒
    cls_metrics = compute_cls_metrics(y_true, y_pred)
    return losses, acces, avg_inference_time, throughput, cls_metrics # 返回平均损失和准确率


def format_metric_summary(metrics):
    return (
        "acc:{acc:.2f} macroF1:{macro_f1:.2f} balAcc:{balanced_acc:.2f} "
        "kappa:{kappa:.2f} shiftAcc:{shift_acc:.2f} robustDrop:{robustness_drop:.2f} "
        "robustRatio:{robustness_ratio:.4f} latency:{inference_time:.4f}ms/sample "
        "throughput:{throughput:.2f}sample/s params:{params} flops:{flops}"
    ).format(**metrics)

def train(model, optimizer, train_loader, test_loader, scheduler,cfg,exp_path,tb_writer):
    since = time.time()  # 记录训练开始时间
    best_acc = -1  # 初始化最佳准确度为-1，以便跟踪最佳模型
    f = open(os.path.join(exp_path, "{}.txt".format(args.txt_name)), "w")  # 打开一个用于写入训练过程信息的文件
    complexity_logged = False
    complexity_params = 0
    complexity_flops = 0
    best_metrics = None

    for epoch in range(args.epoch):
        # 在训练集上执行一个周期的训练，并获取训练损失和准确度
        train_losses, train_acces = train_one_epoch(model, optimizer, train_loader)
        # 在测试集上评估模型性能，获取测试损失和准确度
        test_losses, test_acces, avg_inference_time, throughput, cls_metrics = evaluation(model, test_loader, shift=False)
        shift_losses, shift_acces, _, _, _ = evaluation(model, test_loader, shift=True)
        robustness_drop = test_acces - shift_acces
        robustness_ratio = shift_acces / max(test_acces, 1e-9)
        if not complexity_logged:
            sample_batch = next(iter(test_loader))[0]
            sample_batch = sample_batch[:1].cuda() if torch.cuda.is_available() else sample_batch[:1]
            complexity_params, complexity_flops = estimate_model_complexity(model, sample_batch)
            complexity_logged = True
        current_metrics = {
            "acc": test_acces,
            "macro_f1": cls_metrics["macro_f1"],
            "balanced_acc": cls_metrics["balanced_acc"],
            "kappa": cls_metrics["kappa"],
            "shift_acc": shift_acces,
            "robustness_drop": robustness_drop,
            "robustness_ratio": robustness_ratio,
            "inference_time": avg_inference_time,
            "throughput": throughput,
            "params": complexity_params,
            "flops": complexity_flops,
        }
        # 如果当前测试准确度高于历史最佳准确度，更新最佳准确度并保存模型参数
        if test_acces > best_acc:
            best_acc = test_acces
            best_metrics = current_metrics.copy()
            state_dict = dict(epoch=epoch + 1, 
                            model=model.state_dict(), 
                            acc=test_acces,
                            inference_time=avg_inference_time,
                            macro_f1=cls_metrics["macro_f1"],
                            balanced_acc=cls_metrics["balanced_acc"],
                            kappa=cls_metrics["kappa"],
                            shift_acc=shift_acces,
                            robustness_drop=robustness_drop,
                            throughput=throughput,
                            params=complexity_params,
                            flops=complexity_flops)  # 保存扩展指标
            name = os.path.join(exp_path, "ckpt", "best.pth")
            os.makedirs(os.path.dirname(name), exist_ok=True)
            torch.save(state_dict, name)

        scheduler.step()  # 更新学习率调度器

        tags = ['train_losses',  # 定义要记录的训练信息的标签
                'train_acces',
                'test_losses',
                'test_acces']
        tb_writer.add_scalar(tags[0], train_losses, epoch + 1)  # 将训练信息写入TensorBoard
        tb_writer.add_scalar(tags[1], train_acces, epoch + 1)
        tb_writer.add_scalar(tags[2], test_losses, epoch + 1)
        tb_writer.add_scalar(tags[3], test_acces, epoch + 1)
        tb_writer.add_scalar('inference_time_ms_per_sample', avg_inference_time, epoch + 1)
        tb_writer.add_scalar('throughput_samples_per_s', throughput, epoch + 1)
        tb_writer.add_scalar('macro_f1', cls_metrics["macro_f1"], epoch + 1)
        tb_writer.add_scalar('balanced_acc', cls_metrics["balanced_acc"], epoch + 1)
        tb_writer.add_scalar('cohen_kappa', cls_metrics["kappa"], epoch + 1)
        tb_writer.add_scalar('shift_acc', shift_acces, epoch + 1)
        tb_writer.add_scalar('robustness_drop', robustness_drop, epoch + 1)
        tb_writer.add_scalar('robustness_ratio', robustness_ratio, epoch + 1)
        # # 使用tqdm包装循环以查看进度
        # for tag in tqdm(tags, desc=f"Epoch {epoch + 1}/{args.epoch}"):
        #     tb_writer.add_scalar(tag, train_losses, epoch + 1)
        # 打印训练过程信息，以及将信息写入文件
        if (epoch + 1) % args.print_freq == 0: #  print_freq指定为1 则每轮都打印
            msg = (
                "epoch:{} model:{} train loss:{:.2f} acc:{:.2f} test loss:{:.2f} acc:{:.2f} "
                "macroF1:{:.2f} balAcc:{:.2f} kappa:{:.2f} shiftAcc:{:.2f} robustDrop:{:.2f} "
                "latency:{:.4f}ms/sample throughput:{:.2f}sample/s params:{} flops:{}\n"
            ).format(
                epoch + 1,
                args.model_names,
                train_losses,
                train_acces,
                test_losses,
                test_acces,
                cls_metrics["macro_f1"],
                cls_metrics["balanced_acc"],
                cls_metrics["kappa"],
                shift_acces,
                robustness_drop,
                avg_inference_time,
                throughput,
                complexity_params,
                complexity_flops
            )
            print(msg)
            f.write(msg)
            f.flush()
    # 输出训练结束后的最佳准确度和总训练时间
    msg_best = "model:{} best acc:{:.2f}\n".format(args.model_names, best_acc)
    msg_metrics = "best metrics: {}\n".format(format_metric_summary(best_metrics))
    time_elapsed = "traninng time: {}\n".format(time.time() - since)
    paragramset = "epoch:{} lr:{} batch_size:{} momentum:{} wd:{} seed:{}".format(
        args.epoch,args.lr,cfg.batch_size,args.momentum,args.weight_decay,args.seed)
    print(msg_best)
    f.write(msg_best)
    f.write(msg_metrics)
    f.write(time_elapsed)
    f.write(paragramset)
    f.close()
    return {
        "best_acc": best_acc,
        "best_metrics": best_metrics,
        "params": complexity_params,
        "flops": complexity_flops
    }

def process_subject(args_tuple):
    
    dataCfg, subject_id, args, current_time = args_tuple
    seed_torch(seed=args.seed)
    
    paths_s = glob.glob(os.path.join(dataCfg.root_path, subject_id))
    if(dataCfg.loader.endswith('stim')):
        train_loader, test_loader = loader_dict[dataCfg.loader](dataCfg, paths_s[0],args.loader_workers,args.filters,args.fesfs,args.amp,args.stim,args.wave_form)
    else:
        train_loader, test_loader = loader_dict[dataCfg.loader](dataCfg, paths_s[0],args.loader_workers,args.filters)
    print(f'读取数据集 {subject_id} 成功...')
    
    # 每个进程创建独立的模型实例
    model = model_dict[args.model_names](
        num_classes=17,
        input_height=int(dataCfg.seq_lens[0]),
        input_channels=int(dataCfg.channel)
    ).cuda()

    
    optimizer = optim.Adam(  # 创建随机梯度下降 (SGD) 优化器
            model.parameters(),
            lr=args.lr
            # momentum=args.momentum,
            # nesterov=True,
            # weight_decay=args.weight_decay,
        ) 
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epoch)
    
    
    if setcombine  != '':
        exp_path = "./report/{}/{}/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml,setcombine, subject_id, args.exp_postfix)  # 创建实验结果文件夹的路径
        tb_path = "runs/{}/{}/{}/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml,setcombine,subject_id, args.exp_postfix, current_time)# 创建 TensorBoard 日志目录路径
    else:
        exp_path = "./report/{}/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml, subject_id, args.exp_postfix)
        tb_path = "runs/{}/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml, subject_id, args.exp_postfix, current_time)
    os.makedirs(exp_path, exist_ok=True)
    tb_writer = SummaryWriter(log_dir=tb_path)
    
    # 定义数据
    data = "model:{} dataset:{} epoch:{} lr:{} batch_size:{} momentum:{} wd:{} seed:{}".format(
        args.model_names,dataCfg.dataset,args.epoch,args.lr,dataCfg.batch_size,args.momentum,args.weight_decay,args.seed)

    # 打开文件并写入数据
    with open("{}/output.txt".format(tb_path), "w", encoding="utf-8") as file:
        file.write(data)
        
    train_result = train(model, optimizer, train_loader, test_loader, scheduler,dataCfg,exp_path,tb_writer)  # 开始训练过程
    best_acc = train_result["best_acc"]
    subject_accuracies.append(best_acc)

    # 绘制混淆矩阵
    try:
        y_gt = []
        y_pred = []
        for index, (imgs, labels) in enumerate(test_loader):
            labels_pd = model(imgs.to('cuda'))
            predict_np = np.argmax(labels_pd.cpu().detach().numpy(), axis=-1)   # array([0,5,1,6,3,...],dtype=int64)
            labels_np = labels.numpy()                                          # array([0,5,0,6,2,...],dtype=int64)
            
            y_pred.extend(predict_np)
            y_gt.extend(labels_np)
        # print("Unique labels in y_gt:", np.unique(y_gt))  # 查看实际存在的标签值
        # print("Number of classes:", len(np.unique(y_gt)))  # 查看实际类别数
        draw_confusion_matrix(label_true=y_gt,			# y_gt=[0,5,1,6,3,...]
                            label_pred=y_pred,	    # y_pred=[0,5,1,6,3,...]
                            label_name=["1","2", "3", "4", "5", "6", "7","8", "9", "10", "11", "12", "13", "14","15", "16", "17"],
                            title="Confusion Matrix",
                            pdf_save_path=f"{tb_path}/Confusion_Matrix.jpg",
                            dpi=300)
    except Exception as e:
        print(f"绘制混淆矩阵时发生错误: {e}")

    
    return subject_id, train_result["best_metrics"]

if __name__ == "__main__":
    current_time = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    
    # 创建数据集和数据加载器
    with open(f'./dataloaders/cfgs/{args.yaml}.yaml') as cfg_file:
        cfg = CN.load_cfg(cfg_file)
        print('读取设置文件成功...')
        
    dataCfg = cfg['DatasetConfig']
    if args.stim == "dlfilter":
        actual_fesfs = args.fesfs
        if actual_fesfs is None and hasattr(dataCfg, "fesfs") and dataCfg.fesfs:
            actual_fesfs = dataCfg.fesfs
        amp = args.amp if args.amp is not None else 0
        wave_form = args.wave_form if args.wave_form is not None else "square"
        ensure_deep_denoiser_checkpoint(
            data_cfg=dataCfg,
            fesfs=actual_fesfs,
            amp=amp,
            wave_form=wave_form,
            denoiser_lr=args.denoiser_lr,
            force_retrain=args.denoiser_force_retrain,
        )
    subject_accuracies=[]
    
    subjects = [f"{dataCfg.subject_form}{i}" for i in range(1, dataCfg.subject_num+1)]
    params = [(dataCfg, subj, args, current_time) for subj in subjects]
    
    if args.train_workers == 0:
        results = [process_subject(param) for param in params]
    else:
            # 使用进程池并行处理
        with Pool(args.train_workers) as pool:  # 使用CPU核心数
            results = pool.map(process_subject, params)
    
    
    if setcombine  != '':
        result_path = "./report/{}/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml,setcombine)  # 创建实验结果文件夹的路径
    else:
        result_path = "./report/{}/{}/{}".format(dataCfg.dataset, args.model_names,args.yaml)  # 创建实验结果文件夹的路径
    os.makedirs(result_path, exist_ok=True)
    fb_path = os.path.join(result_path, "avrg_{}_{}.txt".format(args.txt_name,current_time))
    with open(fb_path, "w") as fb:
        metric_keys = [
            "acc",
            "macro_f1",
            "balanced_acc",
            "kappa",
            "shift_acc",
            "robustness_drop",
            "robustness_ratio",
            "inference_time",
            "throughput",
            "params",
            "flops",
        ]
        metric_totals = {key: 0.0 for key in metric_keys}
        for subject_id, metrics in results:
            fb.write(f"{subject_id} {format_metric_summary(metrics)}\n")
            for key in metric_keys:
                metric_totals[key] += metrics[key]
            subject_accuracies.append(metrics["acc"])
        
        metric_means = {key: metric_totals[key] / len(results) for key in metric_keys}
        average_accuracy = metric_means["acc"]
        fb.write(f"Average metrics across all subjects: {format_metric_summary(metric_means)}\n")
        fb.write(
            "model:{} dataset:{} epoch:{} lr:{} batch_size:{} momentum:{} wd:{} seed:{}".format(
        args.model_names,dataCfg.dataset,args.epoch,args.lr,dataCfg.batch_size,args.momentum,args.weight_decay,args.seed))
    
    print(f"所有subject处理完成，平均精度：{average_accuracy:.2f}")
