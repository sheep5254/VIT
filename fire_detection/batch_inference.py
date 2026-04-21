"""
批量推理脚本 - ViT 火灾检测模型
使用说明：
  python batch_inference.py --image-dir path/to/images/
"""

import argparse
import torch
from PIL import Image
from torchvision import transforms
import timm
import time
import os
from pathlib import Path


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


def predict_batch(image_dir: str, model_path: str = "fire_vit_tiny_best.pth", 
                  batch_size: int = 8):
    """
    批量推理图像文件夹
    
    Args:
        image_dir: 图像文件夹路径
        model_path: 模型权重路径
        batch_size: 批处理大小
    
    Returns:
        预测结果列表
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载模型
    model = load_model(model_path, device)
    
    # 预处理配置
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225]),
    ])
    
    # 获取所有图像文件
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    image_files = []
    
    for file in sorted(os.listdir(image_dir)):
        if file.lower().endswith(image_extensions):
            image_files.append(os.path.join(image_dir, file))
    
    if not image_files:
        print(f"❌ 在 {image_dir} 中未找到图像文件")
        return []
    
    print(f"📁 找到 {len(image_files)} 张图像")
    print(f"🔄 开始批量推理...\n")
    
    results = []
    class_names = ['NON-FIRE', 'FIRE']
    total_time = 0
    
    # 分批处理
    for batch_idx in range(0, len(image_files), batch_size):
        batch_files = image_files[batch_idx:batch_idx + batch_size]
        batch_images = []
        
        # 加载批量图像
        for image_path in batch_files:
            try:
                image = Image.open(image_path).convert('RGB')
                batch_images.append((image_path, transform(image)))
            except Exception as e:
                print(f"⚠️  跳过 {image_path}: {str(e)}")
                continue
        
        if not batch_images:
            continue
        
        # 推理
        batch_tensor = torch.stack([img for _, img in batch_images]).to(device)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model(batch_tensor)
            probs = torch.softmax(outputs, dim=1)
        batch_time = (time.time() - start_time) * 1000
        total_time += batch_time
        
        # 解析结果
        for (image_path, _), prob in zip(batch_images, probs):
            confidence, pred_class = torch.max(prob, dim=0)
            result = {
                'image_path': os.path.basename(image_path),
                'prediction': class_names[pred_class.item()],
                'confidence': confidence.item() * 100,
            }
            results.append(result)
    
    return results, total_time, len(image_files)


def main():
    parser = argparse.ArgumentParser(description="ViT 火灾检测 - 批量推理")
    parser.add_argument("--image-dir", type=str, required=True, help="输入图像文件夹")
    parser.add_argument("--model-path", type=str, default="fire_vit_tiny_best.pth", 
                       help="模型权重路径")
    parser.add_argument("--batch-size", type=int, default=8, help="批处理大小")
    parser.add_argument("--output", type=str, default=None, help="输出结果保存路径（CSV格式）")
    
    args = parser.parse_args()
    
    print(f"\n{'='*70}")
    print("ViT-Tiny 火灾检测 - 批量推理")
    print(f"{'='*70}")
    
    results, total_time, num_images = predict_batch(
        args.image_dir, 
        args.model_path, 
        args.batch_size
    )
    
    if not results:
        print("❌ 推理失败，无有效结果")
        return
    
    # 统计统计
    fire_count = sum(1 for r in results if r['prediction'] == 'FIRE')
    non_fire_count = len(results) - fire_count
    avg_time = total_time / len(results)
    fps = 1000 / avg_time
    
    print(f"\n{'='*70}")
    print("📊 推理结果汇总")
    print(f"{'='*70}")
    print(f"✅ 总处理图像数:     {len(results)}")
    print(f"🔴 火灾检测:         {fire_count} 张 ({fire_count/len(results)*100:.1f}%)")
    print(f"🟢 非火灾:          {non_fire_count} 张 ({non_fire_count/len(results)*100:.1f}%)")
    print(f"⚡ 平均推理时间:     {avg_time:.2f} ms/图")
    print(f"🚀 推理帧率:         {fps:.2f} FPS")
    print(f"🖥️  总耗时:          {total_time:.2f} ms")
    print(f"{'='*70}\n")
    
    # 详细结果
    print("📝 详细结果:")
    print(f"{'图像文件':<40} {'结果':<12} {'置信度':<10}")
    print("-" * 70)
    for result in results:
        print(f"{result['image_path']:<40} {result['prediction']:<12} {result['confidence']:>6.2f}%")
    
    # 保存结果
    if args.output:
        import csv
        with open(args.output, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Image', 'Prediction', 'Confidence (%)'])
            for result in results:
                writer.writerow([
                    result['image_path'],
                    result['prediction'],
                    f"{result['confidence']:.2f}"
                ])
        print(f"\n💾 结果已保存到: {args.output}")
    
    # 警告信息
    if fire_count > 0:
        print(f"\n🔴 警告：检测到 {fire_count} 张火灾图像！")


if __name__ == "__main__":
    main()
