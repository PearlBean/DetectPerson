import os
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models

from torch.amp import autocast
from torch.amp import GradScaler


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


# =====================
# DATASET
# =====================
class PA100KDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.df = load_annotations(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # ===== IMAGE =====
        img_path = str(self.df.iloc[idx, 0]).replace("\\", "/")
        image = Image.open(img_path).convert("RGB")

        # ===== LABEL =====
        # bỏ cột gender (string), lấy từ cột 2 trở đi
        label = self.df.iloc[idx, 2:].values.astype("float32")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label)


# =====================
# MAIN
# =====================
def main():

    # =====================
    # CONFIG
    # =====================
    TRAIN_CSV = "train.csv"
    VAL_CSV = "val.csv"

    BATCH_SIZE = 16
    EPOCHS = 100
    LR = 1e-4
    NUM_CLASSES = 8   # ⚠️ theo CSV của bạn

    PATIENCE = 7

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    # =====================
    # TRANSFORM
    # =====================
    train_tf = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
    ])

    # =====================
    # DATA
    # =====================
    train_ds = PA100KDataset(TRAIN_CSV, train_tf)
    val_ds   = PA100KDataset(VAL_CSV, val_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # =====================
    # MODEL
    # =====================
    model = models.resnet50(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)

    # =====================
    # LOSS + OPTIM
    # =====================
    # Tính pos_weight từ train CSV để xử lý class imbalance
    # pos_weight[i] = (num_negative[i] / num_positive[i])
    train_df = load_annotations(TRAIN_CSV)
    label_cols = train_df.columns[2:]
    pos_counts = train_df[label_cols].sum().values          # số mẫu dương
    neg_counts = len(train_df) - pos_counts                 # số mẫu âm
    pos_weight = torch.tensor(neg_counts / pos_counts, dtype=torch.float32).to(DEVICE)
    print("[INFO] pos_weight:", pos_weight.cpu().numpy().round(3))

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=3, factor=0.5
    )

    scaler = GradScaler("cuda")

    # =====================
    # TRAIN
    # =====================
    def train_one_epoch():
        model.train()
        total_loss = 0

        for imgs, labels in train_loader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)

            with autocast("cuda"):
                outputs = model(imgs)
                loss = criterion(outputs, labels)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        return total_loss / len(train_loader)

    # =====================
    # VALIDATE
    # =====================
    def validate():
        model.eval()
        total_loss = 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(imgs)
                loss = criterion(outputs, labels)

                total_loss += loss.item()

        return total_loss / len(val_loader)

    # =====================
    # TRAIN LOOP
    # =====================
    best_loss = float("inf")
    early_stop_counter = 0

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch()
        val_loss = validate()

        scheduler.step(val_loss)

        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")

        # save best
        if val_loss < best_loss:
            best_loss = val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), "best_model2.pth")
            print("✅ Save best model")
        else:
            early_stop_counter += 1
            print(f"⏳ No improve ({early_stop_counter}/{PATIENCE})")

        if early_stop_counter >= PATIENCE:
            print("⛔ Early stopping triggered")
            break

    print("🎯 Training done")


# =====================
# ENTRY POINT
# =====================
if __name__ == "__main__":
    main()