# fenxuan

2nd-EBDSC-main 项目代码仓库，当前包含两条可运行主线：

1. baseline：`tcn_pos_all.py`（原始训练/验证/测试流程）
2. soft prior fusion：`UMAP + HDBSCAN` 先验缓存 + `train_soft_fusion.py`

## 数据集

仓库已包含：

- `训练数据集/信号类型1~12训练集.txt`
- `验证数据集/验证集1~3.txt`

注意：验证集单文件较大（>100MB），使用 **Git LFS** 管理。首次克隆后请执行：

```bash
git lfs install
git lfs pull
```

## 环境准备

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install -r requirements.txt
pip install umap-learn hdbscan
```

### Windows

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip setuptools wheel
pip install -r requirements.txt
pip install umap-learn hdbscan
```

## 运行命令

### 1) baseline 训练

```bash
python3 tcn_pos_all.py --cuda 0 --batch_size 6 --max_epoch 400 --plot_mode save_only
```

### 2) 结构审计 + 固定窗口导出

```bash
python3 audit_baseline_structure.py --cuda 0 --batch_size 6 --dump_windows artifacts/windows_fixed_full
```

### 3) 并行构建 prior cache

```bash
python3 -m presort_ebdsc.build_prior_cache \
  --windows_dir artifacts/windows_fixed_full \
  --out_dir artifacts/prior_cache \
  --n_jobs 16 \
  --chunk_size 64 \
  --parallel_backend loky
```

### 4) soft fusion 训练

```bash
python3 train_soft_fusion.py \
  --cuda 0 \
  --windows_dir artifacts/windows_fixed_full \
  --prior_dir artifacts/prior_cache \
  --batch_size 6 \
  --max_epoch 400 \
  --plot_mode save_only
```

## 关键说明

- baseline 默认 `batch_size=6`。
- baseline 已增加 `mloss` 缺失时安全回退：优先 `*_mloss.pth`，否则回退 `*_cp-*.pth`，都不存在则使用内存模型继续评估。
- prior cache 构建器支持并行，不改变先验算法定义。
- 数据读取已兼容两种路径：
  - `../训练数据集` / `../验证数据集`
  - `./训练数据集` / `./验证数据集`

## 目录（核心）

- `tcn_pos_all.py`：baseline 训练入口
- `audit_baseline_structure.py`：结构审计与固定窗口导出
- `presort_ebdsc/build_prior_cache.py`：先验缓存构建（支持并行）
- `train_soft_fusion.py`：soft fusion 训练入口
- `dataset_with_priors.py`：主输入与先验联合数据集
- `model_soft_fusion.py`：late fusion 模型

## 持续更新

```bash
git add -A
git commit -m "update: your message"
git push
```
