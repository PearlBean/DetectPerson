import os
import random

import pandas as pd
from PIL import Image, ImageFilter

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode


TRAIN_CSV = "train.csv"
VAL_CSV = "val.csv"
OUT_MODEL = "best_model_crowd.pth"
BATCH_SIZE = 16
EPOCHS = 100
LR = 1e-4
NUM_CLASSES = 8
PATIENCE = 7
TARGET_SIZE = (256, 128)


def load_annotations(csv_file):
    df = pd.read_csv(csv_file)

    if {"gender", "is_male"}.issubset(df.columns):
        expected_is_male = (
            df["gender"].astype(str).str.strip().str.lower().eq("male").astype("float32")
        )
        if not df["is_male"].astype("float32").equals(expected_is_male):
            print(f"[WARN] Fixed inverted 'is_male' labels in {csv_file}")
            df["is_male"] = expected_is_male

    return df


class CrowdAugment:
    def __init__(self, out_h=256, out_w=128):
        self.out_h = out_h
        self.out_w = out_w
        self.color_jitter = transforms.ColorJitter(
            brightness=0.22, contrast=0.22, saturation=0.12, hue=0.03
        )
        self.to_tensor = transforms.ToTensor()
        self.erase = transforms.RandomErasing(
            p=0.35,
            scale=(0.02, 0.18),
            ratio=(0.25, 3.0),
            value="random",
        )

    def _paste_small_person(self, image):
        background = image.resize((self.out_w, self.out_h), Image.BILINEAR)
        if random.random() < 0.45:
            background = background.filter(
                ImageFilter.GaussianBlur(radius=random.uniform(0.6, 1.6))
            )

        person_scale = random.uniform(0.58, 1.0)
        person_w = max(40, int(self.out_w * person_scale))
        person_h = max(80, int(self.out_h * person_scale))
        person = image.resize((person_w, person_h), Image.BILINEAR)

        canvas = background.copy()
        max_x = max(0, self.out_w - person_w)
        max_y = max(0, self.out_h - person_h)
        paste_x = random.randint(0, max_x)
        paste_y = (
            random.randint(max(0, self.out_h - person_h - 30), max_y)
            if max_y > 0
            else 0
        )
        canvas.paste(person, (paste_x, paste_y))
        return canvas

    def __call__(self, image):
        image = self._paste_small_person(image)

        if random.random() < 0.5:
            image = transforms.functional.hflip(image)

        image = self.color_jitter(image)

        if random.random() < 0.25:
            image = image.filter(
                ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.2))
            )

        tensor = self.to_tensor(image)
        tensor = self.erase(tensor)
        return tensor


class PA100KDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.df = load_annotations(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = str(self.df.iloc[idx, 0]).replace("\\", "/")
        image = Image.open(img_path).convert("RGB")
        label = self.df.iloc[idx, 2:].values.astype("float32")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label)


def build_loaders(device):
    train_tf = CrowdAugment(out_h=TARGET_SIZE[0], out_w=TARGET_SIZE[1])
    val_tf = transforms.Compose([
        transforms.Resize(TARGET_SIZE, interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])

    train_ds = PA100KDataset(TRAIN_CSV, train_tf)
    val_ds = PA100KDataset(VAL_CSV, val_tf)

    num_workers = min(4, os.cpu_count() or 1)
    pin_memory = device == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Saving best crowd model to: {OUT_MODEL}")

    train_loader, val_loader = build_loaders(device)

    model = models.resnet50(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(device)

    train_df = load_annotations(TRAIN_CSV)
    label_cols = train_df.columns[2:]
    pos_counts = train_df[label_cols].sum().values
    neg_counts = len(train_df) - pos_counts
    pos_weight = torch.tensor(neg_counts / pos_counts, dtype=torch.float32).to(device)
    print("[INFO] pos_weight:", pos_weight.cpu().numpy().round(3))

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=3,
        factor=0.5,
    )
    scaler = GradScaler(enabled=use_amp)

    def train_one_epoch():
        model.train()
        total_loss = 0.0

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=device, enabled=use_amp):
                outputs = model(imgs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        return total_loss / len(train_loader)

    def validate():
        model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with autocast(device_type=device, enabled=use_amp):
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)

                total_loss += loss.item()

        return total_loss / len(val_loader)

    best_loss = float("inf")
    early_stop_counter = 0

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch()
        val_loss = validate()
        scheduler.step(val_loss)

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), OUT_MODEL)
            print("[INFO] Saved improved crowd model")
        else:
            early_stop_counter += 1
            print(f"[INFO] No improve ({early_stop_counter}/{PATIENCE})")

        if early_stop_counter >= PATIENCE:
            print("[INFO] Early stopping triggered")
            break

    print("[INFO] Crowd-robust training done")


if __name__ == "__main__":
    main()
