# EMG Gesture Classification — Training

This repository provides training code for surface EMG (sEMG) gesture classification. It supports **deep learning** models (CNN, LSTM,  Transformer, CNN4M, and variants) and a **classical machine learning** pipeline (LDA, KNN, SVM, random forest, MLP) with hand-crafted features. Data loaders cover multiple dataset layouts; optional pipelines include stimulation-artifact suppression (comb, adaptive, wavelet, ICA-based, and learnable denoisers), distribution-shift evaluation during testing, and TensorBoard logging with checkpointing.

## Repository layout

| Path | Description |
|------|-------------|
| `train.py` | Main deep-learning entry: per-subject training, optional multiprocessing, TensorBoard, best checkpoints, confusion matrices |
| `ML_train.py` | Classical ML training, feature extraction, and evaluation |
| `utils.py` | Training helpers (`AverageMeter`, `accuracy`, etc.) |
| `alg/` | Model implementations and `model_dict` registry |
| `dataloaders/` | Loaders, `loader_dict`, and `cfgs/*.yaml` dataset and experiment settings |
| `process/` | Confusion-matrix plotting, `feature_utils`, and filter / deep-denoiser modules |
| `process/filter/checkpoints/` | Default location for saved deep-denoiser weights (tracked via `.gitkeep`) |

## Requirements

Install Python dependencies:

```bash
pip install -r requirements-training.txt
```

Install [PyTorch](https://pytorch.org) with a CUDA build that matches your system; `torch` / `torchvision` are not pinned to a specific CUDA version in this file.

## Data and configuration

- Each subject folder must contain the files expected by the chosen loader (for common Nina-style setups: `emg.txt`, `restimulus.txt`, `rerepetition.txt`; see `dataloaders/dataloader.py` and `ML_train.py` for details).
- Set `DatasetConfig` in `dataloaders/cfgs/<name>.yaml`: `root_path`, `subject_num`, `channel`, `seq_lens`, `loader`, and related fields. Use **relative paths** where possible so experiments are portable across machines.

## Usage

Run from the **repository root** (the directory that contains `train.py`, `alg/`, `dataloaders/`, and `process/`). `train.py` sets the working directory to its location so paths such as `./dataloaders/cfgs/...`, `./report/`, and `./runs/` resolve correctly.

```bash
python train.py --help
python ML_train.py --help
```

**Deep learning** (example):

```bash
python train.py --model_names CNN4M --yaml Nina_db5_200 --epoch 50 --lr 0.005 --gpu_id 0
```

**Classical ML** (example):

```bash
python ML_train.py --model_names KNN --features MAV --yaml Nina_db5_200
```

When using options such as `dlfilter`, the code may spawn `process/filter/train_deep_denoiser.py` to train or refresh a deep denoiser; ensure data paths and parameters such as `fesfs` and `amp` are set consistently with your configuration.

## Database

- Before training, please ensure there are data in /data/YOURDATA ,e.g. /data/ninapro. You can edit root in yaml file. 

- Ninapro database is available at: https://ninapro.hevs.ch/

  
