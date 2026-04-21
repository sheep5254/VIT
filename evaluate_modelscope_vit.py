import torch
from torchvision import transforms
from PIL import Image
import os
import json
import time
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

def main():
    # 强制要求 PyTorch 使用纯 CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    
    print("1. 定位本地已下载的 ModelScope 模型和测试资源...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, 'modelscope_resources', 'damo', 'cv_vit-base_image-classification_ImageNet-labels')
    model_path = os.path.join(model_dir, 'pytorch_model.pt')
    config_path = os.path.join(model_dir, 'configuration.json')
    test_img_path = os.path.join(model_dir, 'resources/test.jpg')

    if not all(os.path.exists(p) for p in [model_path, config_path, test_img_path]):
        print("错误：找不到模型文件、配置文件或测试图片。请先确保已成功下载 ModelScope 资源。")
        return

    print(f"   - 模型权重: {model_path}")
    print(f"   - 配置文件: {config_path}")
    print(f"   - 测试图片: {test_img_path}")

    print("\n2. 使用 ModelScope Pipeline 加载本地模型...")
    # 使用 Pipeline API，这是 ModelScope 推荐的加载方式
    image_classification_pipeline = pipeline(
        Tasks.image_classification,
        model=model_dir
    )
    model = image_classification_pipeline.model
    model.eval()

    print("\n3. 对模型进行 CPU 动态量化 (Float32 -> INT8)...")
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=torch.qint8
    )
    print("   - 量化完成。")

    print("\n4. 加载标签和测试图片...")
    with open(config_path, 'r') as f:
        config = json.load(f)
        id2label = config['id2label']
    
    img = Image.open(test_img_path).convert('RGB')

    print("\n5. 图像预处理...")
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) # ModelScope ViT 使用不同的归一化参数
    ])
    input_tensor = transform(img).unsqueeze(0)
    print("   - 预处理完成。")

    print("\n6. 执行纯 CPU AI 推理并测速...")
    # 预热
    with torch.no_grad():
        _ = quantized_model(input_tensor)
        
    start_time = time.time()
    with torch.no_grad():
        output = quantized_model(input_tensor)
    end_time = time.time()
    
    inference_time_ms = (end_time - start_time) * 1000

    # Pipeline API 直接返回字典，无需手动处理
    with torch.no_grad():
        output = quantized_model(input_tensor)
    
    # ModelScope Pipeline 的输出格式是 {'scores': [...], 'labels': [...]}
    # 我们需要找到最高分的那个
    scores = output['scores']
    labels = output['labels']
    
    # 创建一个 (得分, 标签) 的元组列表并排序
    results = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    
    inference_time_ms = (end_time - start_time) * 1000

    print("\n" + "=" * 50)
    print("🎯 ModelScope ViT-Base 边缘部署 - 最终测试报告 🎯")
    print("=" * 50)
    print(f"🖼️ 测试图片: {test_img_path} (官方自带)")
    print(f"⏱️ 纯 CPU 推理耗时: {inference_time_ms:.2f} 毫秒")
    print(f"⚡ 预估处理帧率 (FPS): {1000 / inference_time_ms:.2f} fps")
    print("\n🔍 识别结果 (Top-5):")
    for i in range(min(5, len(results))):
        prob = results[i][0] * 100
        label = results[i][1]
        print(f"  {i+1}. 【{label}】 - 置信度: {prob:.2f}%")
    print("=" * 50)

if __name__ == '__main__':
    main()
