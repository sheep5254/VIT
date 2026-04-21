"""
单图像推理脚本 - ViT 火灾检测模型
使用说明：
  python simple_inference.py --image-path path/to/image.jpg
"""

import argparse
import torch
from PIL import Image
from torchvision import transforms
import timm
import time


def load_model(model_path: str, device: torch.device = torch.device('cpu')):
    """加载训练好的模型"""
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=2)
    checkpoint = torch.load(model_path, map_location=device)
    
    # 兼容两种保存格式
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    return model


def predict_image(image_path: str, model_path: str = "fire_vit_tiny_best.pth", 
                  threshold: float = 0.5):
    """
    对单张图像进行推理
    
    Args:
        image_path: 输入图像路径
        model_path: 模型权重路径
        threshold: 火灾置信度阈值 (0-1)
    
    Returns:
        预测结果字典
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载模型
    model = load_model(model_path, device)
    
    # 预处理图像
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225]),
    ])
    
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # 推理
    start_time = time.time()
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred_class = torch.max(probs, dim=1)
    
    inference_time = (time.time() - start_time) * 1000  # 毫秒
    
    class_names = ['NON-FIRE', 'FIRE']
    prediction = class_names[pred_class.item()]
    confidence_value = confidence.item() * 100
    
    result = {
        'image_path': image_path,
        'prediction': prediction,
        'confidence': confidence_value,
        'inference_time_ms': inference_time,
        'device': str(device),
    }
    
    return result


def main():
    parser = argparse.ArgumentParser(description="ViT 火灾检测 - 单图推理")
    parser.add_argument("--image-path", type=str, required=True, help="输入图像路径")
    parser.add_argument("--model-path", type=str, default="fire_vit_tiny_best.pth", 
                       help="模型权重路径")
    parser.add_argument("--threshold", type=float, default=0.5, 
                       help="火灾判定阈值 (0-1)")
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print("ViT-Tiny 火灾检测推理")
    print(f"{'='*60}")
    
    result = predict_image(args.image_path, args.model_path, args.threshold)
    
    print(f"📸 输入图像:        {result['image_path']}")
    print(f"🔮 预测结果:        {result['prediction']}")
    print(f"📊 置信度:         {result['confidence']:.2f}%")
    print(f"⚡ 推理耗时:        {result['inference_time_ms']:.2f} ms")
    print(f"🖥️  运行设备:        {result['device']}")
    print(f"{'='*60}\n")
    
    # 判定是否为火灾
    if result['prediction'] == 'FIRE' and result['confidence'] >= (args.threshold * 100):
        print("🔴 警告：检测到火灾信号！")
    else:
        print("✅ 未检测到火灾")


if __name__ == "__main__":
    main()
