# ViT 火灾检测模型 - 快速开始

## 📦 文件清单

```
VIT/fire_detection/
├── fire_vit_tiny_best.pth          ⭐ 训练好的模型 (23 MB)
├── train_vit_fire_split.py         🔧 训练脚本（可选）
├── evaluate_vit_fire_metrics.py    📊 评估脚本
├── simple_inference.py              🎯 单图推理
├── batch_inference.py               🎯 批量推理
├── fire_dataset/                    📁 训练数据（可选）
│   ├── fire_images/
│   └── non_fire_images/
├── experiment_record_vit_tiny_fire_detailed.md  📄 评估报告
└── README.md                        (本文件)
```

## 🚀 快速开始（3分钟）

### 1️⃣ 环境配置
```bash
cd VIT
pip install -r ../requirements.txt
```

### 2️⃣ 单图推理
```bash
# 推理单张图像
cd fire_detection
python simple_inference.py --image-path test_image.jpg
```

**输出示例:**
```
Input:        test_image.jpg
Result:       FIRE
Confidence:   95.32%
Time:         16.50 ms
Device:       cpu
```

### 3️⃣ 批量推理
```bash
# 推理文件夹中所有图像
python batch_inference.py --image-dir ./test_images/

# 将结果保存为 CSV
python batch_inference.py --image-dir ./test_images/ --output results.csv
```

## 📋 模型性能

| 指标 | 数值 |
|------|------|
| **准确率** | 98.99% |
| **火灾召回率** | 100.00% |
| **误报率** | 4.26% |
| **推理速度** | 16.50 ms (60.62 FPS) |
| **模型大小** | 23 MB |

## 📚 完整说明

详见 `VIT/DEPLOYMENT_GUIDE.md`

---

**最后更新:** 2026-04-21
