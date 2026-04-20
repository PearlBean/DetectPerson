import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# =====================
# CONFIG
# =====================
MODEL_PATH  = "best_model2.pth"
NUM_CLASSES = 8
THRESHOLD   = 0.5
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = [
    "is_male",
    "has_bag",
    "has_backpack",
    "has_hat",
    "has_longsleeves",
    "has_longpants",
    "has_longhair",
    "has_coat_jacket",
]

# Layout
IMG_W, IMG_H   = 300, 430   # kích thước ảnh bên trái
INFO_W         = 460        # chiều rộng panel thông tin
PANEL_H        = IMG_H      # tổng chiều cao panel
FONT           = cv2.FONT_HERSHEY_SIMPLEX
GREEN          = (34, 177, 76)
RED            = (60,  60, 220)
BLACK          = (0,   0,   0)
WHITE          = (255, 255, 255)
GRAY_BG        = (245, 245, 245)

# =====================
# TRANSFORM
# =====================
transform = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
])

# =====================
# LOAD MODEL
# =====================
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

print(f"[INFO] Model loaded from '{MODEL_PATH}' on {DEVICE}")

# =====================
# BUILD INFO PANEL
# =====================
def build_info_panel(probs):
    panel = np.full((PANEL_H, INFO_W, 3), GRAY_BG, dtype=np.uint8)

    # Tiêu đề "Information"
    cv2.putText(panel, "Information", (18, 45),
                FONT, 1.1, BLACK, 2, cv2.LINE_AA)

    # Dòng gender (dựa vào is_male)
    is_male_prob = probs[0]
    if is_male_prob >= THRESHOLD:
        gender_text = f"gender: Male ({is_male_prob:.2f})"
    else:
        gender_text = f"gender: Female ({1 - is_male_prob:.2f})"
    cv2.putText(panel, gender_text, (18, 90),
                FONT, 0.85, GREEN, 2, cv2.LINE_AA)

    # Các thuộc tính còn lại
    y = 130
    for name, prob in zip(CLASS_NAMES, probs):
        text  = f"{name}: {prob:.2f}"
        color = GREEN if prob >= THRESHOLD else RED
        cv2.putText(panel, text, (18, y),
                    FONT, 0.80, color, 2, cv2.LINE_AA)
        y += 36

    return panel

# =====================
# LIVE CAMERA
# =====================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Không mở được camera. Kiểm tra lại thiết bị.")

print("[INFO] Nhấn 'q' để thoát.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARN] Không đọc được frame.")
        break

    # --- Inference ---
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    inp = transform(pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(inp)
        probs  = torch.sigmoid(logits).squeeze().cpu().tolist()

    # --- Ảnh bên trái: resize frame về IMG_W x IMG_H ---
    img_panel = cv2.resize(frame, (IMG_W, IMG_H))

    # --- Panel thông tin bên phải ---
    info_panel = build_info_panel(probs)

    # --- Ghép ngang ---
    combined = np.hstack([img_panel, info_panel])

    cv2.imshow("Pedestrian Attributes", combined)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
