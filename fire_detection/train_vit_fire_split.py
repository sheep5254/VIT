import argparse
import os
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import timm


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def main():
    parser = argparse.ArgumentParser(description="Train ViT-Tiny on fire dataset with train/test split")
    parser.add_argument("--data-dir", type=str, default="fire_dataset", help="Dataset root with class subfolders")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--test-split", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--num-workers", type=int, default=2, help="Dataloader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-path", type=str, default="fire_vit_tiny_best.pth", help="Best model path")
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = datasets.ImageFolder(root=args.data_dir, transform=transform)
    num_classes = len(dataset.classes)
    if num_classes != 2:
        print(f"Warning: expected 2 classes but found {num_classes}: {dataset.classes}")

    test_size = int(len(dataset) * args.test_split)
    train_size = len(dataset) - test_size
    generator = torch.Generator().manual_seed(args.seed)
    train_set, test_set = random_split(dataset, [train_size, test_size], generator=generator)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"Total samples: {len(dataset)}")
    print(f"Train samples: {len(train_set)}")
    print(f"Test samples: {len(test_set)}")
    print(f"Classes: {dataset.classes}")

    model = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    best_acc = 0.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        test_loss, test_acc = evaluate(model, test_loader, device, criterion)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": dataset.classes,
                    "test_acc": best_acc,
                    "epoch": best_epoch,
                },
                args.save_path,
            )

        epoch_time = time.time() - epoch_start
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc*100:.2f}% | "
            f"test_loss={test_loss:.4f}, test_acc={test_acc*100:.2f}% | "
            f"time={epoch_time:.1f}s"
        )

    print("Training complete")
    print(f"Best test accuracy: {best_acc*100:.2f}% at epoch {best_epoch}")
    print(f"Saved best model to: {os.path.abspath(args.save_path)}")


if __name__ == "__main__":
    main()
