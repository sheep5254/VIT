import argparse
import time
import random

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import timm


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Evaluate ViT fire model with detailed metrics")
    parser.add_argument("--data-dir", type=str, default="fire_dataset")
    parser.add_argument("--model-path", type=str, default="fire_vit_tiny_best.pth")
    parser.add_argument("--test-split", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = datasets.ImageFolder(root=args.data_dir, transform=transform)
    test_size = int(len(dataset) * args.test_split)
    train_size = len(dataset) - test_size
    generator = torch.Generator().manual_seed(args.seed)
    _, test_set = random_split(dataset, [train_size, test_size], generator=generator)

    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    checkpoint = torch.load(args.model_path, map_location=device)
    classes = checkpoint.get("classes", dataset.classes)

    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # class index mapping (ImageFolder sorts folder names)
    # expected classes: ['fire_images', 'non_fire_images']
    fire_idx = classes.index("fire_images") if "fire_images" in classes else 0
    non_fire_idx = classes.index("non_fire_images") if "non_fire_images" in classes else 1

    tp = fp = tn = fn = 0
    total = 0

    start_time = time.time()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)

            for p, y in zip(preds, labels):
                p = int(p.item())
                y = int(y.item())

                if y == fire_idx and p == fire_idx:
                    tp += 1
                elif y == non_fire_idx and p == fire_idx:
                    fp += 1
                elif y == non_fire_idx and p == non_fire_idx:
                    tn += 1
                elif y == fire_idx and p == non_fire_idx:
                    fn += 1
                total += 1

    elapsed = time.time() - start_time
    avg_ms = (elapsed / max(total, 1)) * 1000.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    accuracy = (tp + tn) / max(total, 1)
    fire_recall = tp / max(tp + fn, 1)
    non_fire_recall = tn / max(tn + fp, 1)
    false_alarm_rate = fp / max(fp + tn, 1)
    precision_fire = tp / max(tp + fp, 1)
    f1_fire = 2 * precision_fire * fire_recall / max(precision_fire + fire_recall, 1e-12)

    print("=== ViT Fire Detailed Metrics ===")
    print(f"classes: {classes}")
    print(f"test_samples: {total}")
    print(f"confusion_matrix: TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print(f"accuracy: {accuracy*100:.2f}%")
    print(f"fire_recall: {fire_recall*100:.2f}%")
    print(f"non_fire_recall: {non_fire_recall*100:.2f}%")
    print(f"false_alarm_rate: {false_alarm_rate*100:.2f}%")
    print(f"fire_precision: {precision_fire*100:.2f}%")
    print(f"fire_f1: {f1_fire*100:.2f}%")
    print(f"avg_inference_ms_per_image: {avg_ms:.2f}")
    print(f"estimated_fps: {fps:.2f}")


if __name__ == "__main__":
    main()
