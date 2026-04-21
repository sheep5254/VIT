import torch
from torchvision import transforms
from PIL import Image
import urllib.request
import os
import json
import time
import timm
import requests
from torchvision.models import ViT_B_16_Weights

def main():
    # 强制要求 PyTorch 使用纯 CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    
    print("1. 准备测试资源：优先使用本地标签，避免卡在网络...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    labels_path = os.path.join(base_dir, 'imagenet_labels.json')
    local_cfg = os.path.join(
        base_dir,
        'modelscope_resources',
        'damo',
        'cv_vit-base_image-classification_ImageNet-labels',
        'configuration.json'
    )

    imagenet_labels = {}
    if os.path.exists(labels_path):
        with open(labels_path, 'r', encoding='utf-8') as f:
            labels_list = json.load(f)
            imagenet_labels = {str(i): label for i, label in enumerate(labels_list)}
    elif os.path.exists(local_cfg):
        with open(local_cfg, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
            imagenet_labels = cfg.get('id2label', {})
    else:
        labels_url = 'https://mirror.ghproxy.com/https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json'
        try:
            response = requests.get(labels_url, timeout=10)
            response.raise_for_status()
            with open(labels_path, 'w', encoding='utf-8') as f:
                f.write(response.text)
            labels_list = response.json()
            imagenet_labels = {str(i): label for i, label in enumerate(labels_list)}
        except Exception:
            imagenet_labels = {}

    # 最后兜底：使用 torchvision 内置的 ImageNet-1K 类名，避免输出 class_xxx
    if not imagenet_labels:
        categories = ViT_B_16_Weights.IMAGENET1K_V1.meta.get('categories', [])
        imagenet_labels = {str(i): name for i, name in enumerate(categories)}

    print("2. 准备测试资源：优先使用本地测试图片...")
    local_test_img = os.path.join(
        base_dir,
        'modelscope_resources',
        'damo',
        'cv_vit-base_image-classification_ImageNet-labels',
        'resources',
        'test.jpg'
    )
    img_url = 'https://mirror.ghproxy.com/https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg'
    img_path = os.path.join(base_dir, 'test_dog.jpg')
    if os.path.exists(local_test_img):
        img_path = local_test_img
    elif not os.path.exists(img_path):
        urllib.request.urlretrieve(img_url, img_path)
    
    img = Image.open(img_path).convert('RGB')

    print("3. 加载预训练模型 (ViT-Tiny, 识别1000种物品，启动更快)...")
    # ViT-Tiny 已在本机缓存，能更快完成评估并输出结果
    model = timm.create_model('vit_tiny_patch16_224', pretrained=True)
    model.eval()

    print("4. 对模型进行 CPU 动态量化 (Float32 -> INT8)...")
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},  # 仅量化全连接层
        dtype=torch.qint8
    )

    print("5. 图像预处理...")
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img).unsqueeze(0)

    print("6. 执行纯 CPU AI 推理...")
    # 预热一次
    with torch.no_grad():
        _ = quantized_model(input_tensor)
        
    start_time = time.time()
    with torch.no_grad():
        output = quantized_model(input_tensor)
    end_time = time.time()

    # 解析识别结果
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top5_prob, top5_catid = torch.topk(probabilities, 5)

    print("\n" + "=" * 40)
    print("🎯 ViT 边缘设备日常物品识别系统 - 测试结果")
    print("=" * 40)
    print(f"📷 测试图片: {img_path}")
    print(f"⏱️ 纯 CPU 推理耗时: {(end_time - start_time)*1000:.2f} 毫秒")
    print("🔎 识别结果 (Top-5 概率):")
    for i in range(top5_prob.size(0)):
        cat_id = str(top5_catid[i].item())
        prob = top5_prob[i].item() * 100
        label = imagenet_labels.get(cat_id, f"class_{cat_id}")
        print(f"  {i+1}. 【{label}】 - 置信度: {prob:.2f}%")
    print("=" * 40)

if __name__ == '__main__':
    main()
