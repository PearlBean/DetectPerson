from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8s.pt")

    model.train(
        # ===== DATA =====
        data="data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,             
        workers=0,            

        # ===== DEVICE =====
        device=0,
        amp=False,            

        # ===== OPTIMIZER =====
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,

        # ===== AUGMENTATION =====
        translate=0.1,
        scale=0.5,
        mixup=0.1,

        # ===== TRAIN CONTROL =====
        patience=50,
        save_period=10,
        cos_lr=True,

        # ===== LOG =====
        project="runs/detect",
        name="person_detect",
        exist_ok=True,

        # ===== OTHER =====
        seed=42,
    )