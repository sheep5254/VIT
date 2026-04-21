import os
import tarfile
import time
import urllib.request
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
import timm


IMAGENETTE_URLS = [
    "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
    "https://mirror.ghproxy.com/https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
]

# Imagenette folder -> expected label keyword(s)
EXPECTED_KEYWORDS = {
    "n01440764": ["tench"],
    "n02102040": ["english springer"],
    "n02979186": ["cassette player"],
    "n03000684": ["chain saw", "chainsaw"],
    "n03028079": ["church"],
    "n03394916": ["french horn"],
    "n03417042": ["garbage truck"],
    "n03425413": ["gas pump"],
    "n03445777": ["golf ball"],
    "n03888257": ["parachute"],
}


def ensure_imagenette(base_dir: Path) -> Path:
    data_dir = base_dir / "datasets"
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "imagenette2-160"
    if target.exists():
        return target

    archive = data_dir / "imagenette2-160.tgz"
    if not archive.exists():
        last_error = None
        for url in IMAGENETTE_URLS:
            try:
                print(f"下载数据集: {url}")
                urllib.request.urlretrieve(url, archive)
                last_error = None
                break
            except Exception as e:
                last_error = e
        if last_error is not None:
            raise RuntimeError(f"数据集下载失败: {last_error}")

    print("解压数据集...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=data_dir)

    return target


def build_model() -> torch.nn.Module:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    model = timm.create_model("vit_tiny_patch16_224", pretrained=True)
    model.eval()
    model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    return model


def load_categories():
    from torchvision.models import ViT_B_16_Weights

    return ViT_B_16_Weights.IMAGENET1K_V1.meta["categories"]


def evaluate(model, val_dir: Path, categories, max_images: int = 300):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    image_paths = []
    for cls_dir in sorted(val_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        imgs = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        image_paths.extend(imgs)

    image_paths = image_paths[:max_images]
    if not image_paths:
        raise RuntimeError("验证集为空")

    correct = 0
    total = 0
    total_time = 0.0

    with torch.no_grad():
        for img_path in image_paths:
            true_cls = img_path.parent.name
            expected_words = EXPECTED_KEYWORDS.get(true_cls, [])

            img = Image.open(img_path).convert("RGB")
            x = transform(img).unsqueeze(0)

            start = time.time()
            out = model(x)
            end = time.time()
            total_time += end - start

            pred_idx = int(out[0].argmax().item())
            pred_label = categories[pred_idx].lower()

            matched = any(word in pred_label for word in expected_words)
            if matched:
                correct += 1
            total += 1

    avg_ms = (total_time / total) * 1000
    fps = 1000 / avg_ms
    acc = correct / total
    return total, acc, avg_ms, fps


def main():
    base_dir = Path(__file__).resolve().parent
    ds_root = ensure_imagenette(base_dir)
    val_dir = ds_root / "val"

    print("加载模型并量化...")
    model = build_model()
    categories = load_categories()

    print("开始批量评估（300张）...")
    total, acc, avg_ms, fps = evaluate(model, val_dir, categories, max_images=300)

    print("\n================ 评估结果 ================")
    print(f"数据集: {val_dir}")
    print(f"样本数: {total}")
    print(f"Top-1(关键词匹配)准确率: {acc*100:.2f}%")
    print(f"单图平均推理耗时: {avg_ms:.2f} ms")
    print(f"预估FPS: {fps:.2f}")
    print("========================================")


if __name__ == "__main__":
    main()
