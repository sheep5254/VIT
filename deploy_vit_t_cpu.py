import torch
import time
import timm
from torchvision import transforms
from PIL import Image
import urllib.request
import os

def main():
    print("1. 正在初始化 ViT-Tiny 模型...")
    # 使用 timm 加载 ViT-Tiny 预训练模型 (参数量约 5M，非常适合边缘和受限环境)
    # 这里我们只取特征提取并在最后加一个全连接用于二分类（比如火灾检测），
    # 如果只是单纯测试部署，可以保留原始分类头
    model = timm.create_model('vit_tiny_patch16_224', pretrained=True, num_classes=2)
    model.eval()

    print("2. 对模型进行 CPU 动态量化 (Float32 -> INT8)...")
    # 按照 CSDN 教程，使用 PyTorch 的动态量化技术，让全连接层变成 int8，极大地加速 CPU 推理
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},  # 仅对线性层(Linear)进行动态量化
        dtype=torch.qint8
    )
    
    # 保存量化后的模型，以备日后直接加载
    quantized_model_path = 'vit_tiny_quantized_cpu.pt'
    torch.save(quantized_model.state_dict(), quantized_model_path)
    print(f"量化模型已保存至: {quantized_model_path}")
    
    # 获取原始模型和量化模型的文件大小对比
    original_size = sum(p.numel() for p in model.parameters()) * 4 / (1024**2) # in MB, 假设全 float32
    quantized_size = os.path.getsize(quantized_model_path) / (1024**2)
    print(f"模型体积对比: 原始 ~{original_size:.2f} MB -> 量化后 ~{quantized_size:.2f} MB")

    print("\n3. 准备数据预处理管道...")
    # ViT 需要标准的 224x224 输入尺寸
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 生成一张模拟图像 (或者传入你现有的图片)
    dummy_img = torch.randn(1, 3, 224, 224)

    print("4. 测试纯 CPU 推理速度 (预热与测速)...")
    # 预热推理
    with torch.no_grad():
        for _ in range(5):
            _ = quantized_model(dummy_img)

    # 正式测速
    num_tests = 50
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_tests):
            _ = quantized_model(dummy_img)
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_tests * 1000
    fps = 1000 / avg_time
    
    print("-" * 30)
    print(f"雷神设备 (纯 CPU) 部署测试报告:")
    print(f"模型名称: ViT-Tiny (Patch16_224)")
    print(f"部署方式: INT8 动态量化")
    print(f"单图平均耗时: {avg_time:.2f} 毫秒")
    print(f"预估处理帧率 (FPS): {fps:.2f} fps")
    print("-" * 30)

if __name__ == '__main__':
    # 强制让 PyTorch 运行在 CPU 模式
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    main()
