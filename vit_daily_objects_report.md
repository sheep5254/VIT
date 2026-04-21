# ViT 日常物品识别测试记录（CPU）

## 实验环境
- 设备：CPU
- 模型：`vit_tiny_patch16_224`（预训练）
- 优化：PyTorch 动态量化（`torch.quantization.quantize_dynamic`，Linear 层 int8）

## 结果
- 单张推理耗时：`12.22 ms`
- 预估帧率：`81.83 FPS`

### Top-5 识别结果
1. Egyptian cat - 50.41%
2. tiger cat - 24.74%
3. tabby - 15.13%
4. cougar - 5.32%
5. lynx - 2.01%

## 结论
- 识别结果语义合理：测试图主体为猫科动物，Top-5 基本都落在猫科类别。
- 纯 CPU 下速度较快：单图约 12ms，具备实时处理能力。
- 测试图：`modelscope_resources/damo/cv_vit-base_image-classification_ImageNet-labels/resources/test.jpg`