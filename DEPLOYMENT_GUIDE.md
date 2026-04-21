# ViT 火灾检测模型 - 部署指南

## 快速开始

### 1. 环境配置

#### 方式一：使用 pip (推荐)
```bash
# 创建虚拟环境（可选）
python -m venv venv
source venv/bin/activate  # Linux/macOS
# 或在Windows上: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

#### 方式二：使用 conda
```bash
conda create -n vit_fire python=3.10
conda activate vit_fire
pip install -r requirements.txt
```

### 2. 项目结构

```
VIT/
├── fire_detection/                    # 火灾检测模块
│   ├── fire_vit_tiny_best.pth        # 训练好的模型权重 (23MB)
│   ├── train_vit_fire_split.py       # 训练脚本
│   ├── evaluate_vit_fire_metrics.py  # 评估脚本
│   ├── experiment_record_*.md        # 评估报告
│   └── fire_dataset/                 # 数据集
│       ├── fire_images/              # 755 张火灾图像
│       └── non_fire_images/          # 244 张非火灾图像
├── requirements.txt                   # Python 依赖
├── DEPLOYMENT_GUIDE.md               # 本文档
└── ...其他 ViT 模块
```

---

## 使用指南

### 场景 A：直接使用已训练模型进行测试

#### 步骤 1：准备测试数据
将测试图像放入 `fire_detection/test_data/` 文件夹（自动创建）
```
fire_detection/test_data/
├── test_1.jpg
├── test_2.jpg
└── ...
```

#### 步骤 2：运行推理脚本
```bash
cd VIT/fire_detection
python simple_inference.py --image-path test_data/test_1.jpg
```

**输出示例：**
```
Input: test_data/test_1.jpg
Prediction: FIRE (Confidence: 95.32%)
Inference Time: 16.50 ms
```

#### 步骤 3：批量测试
```bash
python batch_inference.py --image-dir test_data/
```

---

### 场景 B：在新设备上进行评估（有测试集）

如果你有原始的 `fire_dataset` 结构（包含 `fire_images/` 和 `non_fire_images/` 子文件夹）：

```bash
cd VIT/fire_detection

# 运行完整评估
python evaluate_vit_fire_metrics.py \
  --data-dir fire_dataset \
  --model-path fire_vit_tiny_best.pth \
  --test-split 0.2 \
  --batch-size 16 \
  --seed 42
```

**输出示例：**
```
Test Accuracy: 98.99%
Fire Recall: 100.00%
Non-Fire Recall: 95.74%
False Alarm Rate: 4.26%
Average Inference Time: 16.50 ms (60.62 FPS)
```

---

### 场景 C：在新数据集上重新训练微调

```bash
cd VIT/fire_detection

# 将新数据集放入 new_dataset/ (需要 fire_images/ 和 non_fire_images/ 子文件夹)

python train_vit_fire_split.py \
  --data-dir new_dataset \
  --epochs 5 \
  --batch-size 16 \
  --lr 1e-4 \
  --test-split 0.2
```

---

## 模型信息

| 项目 | 详情 |
|------|------|
| **模型架构** | Vision Transformer (ViT-Tiny) |
| **参数量** | ~5.7M |
| **模型大小** | 23 MB |
| **输入分辨率** | 224×224 像素 |
| **类别数** | 2 (火灾/非火灾) |
| **预训练权重** | ImageNet-1K 初始化 |
| **设备支持** | CPU / GPU (自动检测) |

---

## 性能指标

### 测试集表现（火灾数据集）

**数据集规模：**
- 训练集：800 张 (火灾: ~604, 非火灾: ~196)
- 测试集：199 张 (火灾: 152, 非火灾: 47)

**分类性能：**
```
总体准确率:        98.99%
火灾检测率(Recall): 100.00%    ← 0 个漏报
非火灾检测率:       95.74%
误报率:             4.26%      ← 低误报
火灾精确率(Prec):   98.70%
火灾 F1 分数:       99.35%
```

**推理速度（CPU）：**
```
单图平均耗时: 16.50 ms
推理帧率:     60.62 FPS
```

---

## 文件说明

### 训练/评估脚本

**`train_vit_fire_split.py`** - 训练脚本
- 功能：使用 ImageNet 预训练权重在火灾数据集上进行微调
- 用法：`python train_vit_fire_split.py --data-dir <path> --epochs <n>`
- 输出：保存最优模型为 `fire_vit_tiny_best.pth`

**`evaluate_vit_fire_metrics.py`** - 评估脚本
- 功能：计算测试集上的详细评估指标（混淆矩阵、样本回收、FPS等）
- 用法：`python evaluate_vit_fire_metrics.py --data-dir <path> --model-path <pth>`
- 输出：打印混淆矩阵和分类指标

**`simple_inference.py`** - 单图推理 [新增]
- 功能：对单张图像进行推理
- 用法：`python simple_inference.py --image-path <path>`

**`batch_inference.py`** - 批量推理 [新增]
- 功能：对文件夹内所有图像进行批量推理
- 用法：`python batch_inference.py --image-dir <path>`

### 数据集

**`fire_dataset/`** - 训练/测试数据集
- `fire_images/`：755 张火灾图像
- `non_fire_images/`：244 张非火灾图像
- 注：ImageFolder 格式，支持自动 train/test 随机分割

### 报告

**`experiment_record_vit_tiny_fire_detailed.md`** - 详细评估报告
- 包含：混淆矩阵、所有分类指标、推理性能、结论

---

## 常见问题

### Q1: 为什么速度这么快（60 FPS）？
**A:** ViT-Tiny 模型只有 5.7M 参数（约 23 MB），相比 ViT-Base（86M）轻量级得多。在 CPU 上能达到实时推理速度。

### Q2: 模型精度会在其他设备上下降吗？
**A:** 不会。模型的权重和参数是固定的，所以在任何设备（Windows/Linux/macOS，CPU/GPU）上的预测结果完全相同。

### Q3: 能导出为 ONNX 或其他格式吗？
**A:** 可以。建议使用 `torch.onnx.export()` 导出 ONNX 格式，获得更高的部署兼容性和速度优化。

### Q4: 测试集中的 4.26% 误报率能接受吗？
**A:** 这取决于应用场景：
- **安全检测**（必须抓住每一个火灾）：接受，因为火灾召回率 100%
- **告警系统**（不能频繁误报）：需要权衡，可考虑调整决策阈值

### Q5: 如何微调模型以降低误报率？
**A:** 可以在 `train_vit_fire_split.py` 中添加类别权重：
```python
class_weights = torch.tensor([1.0, 1.5])  # 加大非火灾类权重
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

---

## 系统要求

| 项目 | 要求 |
|------|------|
| Python | >= 3.8 |
| PyTorch | >= 2.0.0 |
| 内存 | >= 2 GB RAM |
| 磁盘 | >= 500 MB (含数据集) |
| 操作系统 | Windows / Linux / macOS |

---

## 故障排除

### 错误：`ModuleNotFoundError: No module named 'timm'`
**解决方案：**
```bash
pip install timm
```

### 错误：`RuntimeError: Expected all tensors to be on the same device`
**解决方案：** 脚本应自动检测 CPU/GPU，如有问题可强制 CPU：
```python
device = torch.device('cpu')
```

### 推理速度很慢（> 50ms）
**检查项：**
- [ ] 是否在 CPU 上运行？（正常 10-20ms）
- [ ] 图像是否超大？（统一到 224×224）
- [ ] 批次大小是否太大？（建议 ≤ 32）

---

## 文件清单（部署所需）

✅ **必需文件：**
- `fire_vit_tiny_best.pth` - 模型权重
- `evaluate_vit_fire_metrics.py` 或 `simple_inference.py` - 推理脚本
- `requirements.txt` - 依赖配置

✅ **可选文件（用于重新训练）：**
- `train_vit_fire_split.py` - 训练脚本
- `fire_dataset/` - 原始训练数据

---

## 许可证和引用

**模型来源：**
- Vision Transformer (ViT) 架构：Dosovitskiy et al., 2020
- 实现：PyTorch Image Models (timm) 库
- 预训练权重：ImageNet-1K

**训练数据：**
- 火灾数据集：用户提供 (755 + 244 样本)

---

## 联系与支持

如有问题，可查看：
- `experiment_record_vit_tiny_fire_detailed.md` - 详细实验记录
- `train_vit_fire_split.py` / `evaluate_vit_fire_metrics.py` - 代码注释

---

**最后更新：2026-04-21**
