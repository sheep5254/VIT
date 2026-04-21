import os
from modelscope.hub.snapshot_download import snapshot_download

def main():
    print("==================================================")
    print("开始从阿里 ModelScope (魔搭) 拉取教程配套的模型与测试集...")
    print("==================================================")
    
    # 教程 CSDN 中提及的 model id
    # （注：教程作者在描述“日用品”时，实际贴出的包名是 food101 识别模型）
    # 但由于底层都是基于 ViT-Base 架构的各种变体，我们直接把它拉下来
    model_id = 'damo/cv_vit_base_image-classification_food101'
    
    # 获取到的资源保存到这个目录下
    cache_dir = './modelscope_resources'
    os.makedirs(cache_dir, exist_ok=True)
    
    print(f"正在拉取仓库资源: {model_id}")
    print("这可能需要几分钟，请耐心等待（包含模型权重和配套的测试内容）...")
    
    try:
        # snapshot_download 会把整个仓库中包含的文件（如 configuration.json, 权重文件, 示例照片等）都下载下来
        model_dir = snapshot_download(model_id, cache_dir=cache_dir)
        print("\n==================================================")
        print("✅ 下载圆满完成！")
        print(f"📁 全部资源（包含测试集与模型）已保存在目录:")
        print(f"   {model_dir}")
        print("==================================================")
        
        # 顺便检索一下下载下来的目录里有没有 JPG 格式的示例测试图片
        test_images = [f for f in os.listdir(model_dir) if f.endswith('.jpg') or f.endswith('.png')]
        if test_images:
            print("\n发现如下配套测试图片:")
            for img in test_images:
                print(f" - {img}")
        else:
            print("\n注：如果根目录没有图片，可能在对应的 data 文件夹或你需要自己准备一些对应类别的网络图片。")
            
    except Exception as e:
        print(f"拉取时发生错误: {e}")

if __name__ == '__main__':
    main()
