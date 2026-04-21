import os
import time
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

def main():
    # 强行切断GPU，模拟边缘设备的纯CPU环境
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # 我们刚刚下载到本地的模型目录
    model_dir = os.path.join(base_dir, 'modelscope_resources', 'damo', 'cv_vit-base_image-classification_ImageNet-labels')
    # 官方模型自带的测试图片
    img_path = os.path.join(model_dir, 'resources/test.jpg')

    print(f"==========================================")
    print("1. 正在从本地加载阿里魔搭 ViT-Base 大模型...")
    print(f"模型路径: {model_dir}")
    print(f"==========================================")
    
    # 构建图像分类 Pipeline
    inference_pipeline = pipeline(Tasks.image_classification, model=model_dir)

    print(f"\n2. 执行一次前向推理，测试识别能力...")
    print(f"输入图片: {img_path}")
    result = inference_pipeline(img_path)
    
    # 打印前 5 名结果
    print("\n🎯 识别结果 (Top 5):")
    labels = result.get('labels', [])
    scores = result.get('scores', [])
    for i, (label, score) in enumerate(zip(labels[:5], scores[:5])):
        print(f"  {i+1}. 【{label}】 - 置信度: {score*100:.2f}%")

    print("\n3. 连续推理 20 次，测试原版大模型在纯 CPU 下的速度...")
    # 预热预热，避免冷启动影响耗时计算
    for _ in range(3):
        _ = inference_pipeline(img_path)
        
    runs = 20
    start_time = time.time()
    for _ in range(runs):
        _ = inference_pipeline(img_path)
    end_time = time.time()
    
    avg_run_time = (end_time - start_time) / runs * 1000
    fps = 1000 / avg_run_time

    print(f"\n==========================================")
    print(f"   纯 CPU 测速总结 (原版未经量化大模型)  ")
    print(f"==========================================")
    print(f"单图平均处理耗时: {avg_run_time:.2f} 毫秒 (ms)")
    print(f"换算成视频流帧率: {fps:.2f} FPS")
    print(f"模型体积估算: ~330 MB")
    print(f"==========================================")

if __name__ == '__main__':
    main()
