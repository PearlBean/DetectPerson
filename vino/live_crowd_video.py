import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image


# =====================
# CONFIG
# =====================
VIDEO_PATH = "1887-151131664.mp4"
MODEL_PATH = "best_model2.pth"
NUM_CLASSES = 8
THRESHOLD = 0.6
FRAME_SKIP = 2
MIN_BOX_AREA = 7000
DISPLAY_WIDTH = 1280
PLAYBACK_FPS = 8
SMOOTH_ALPHA = 0.45
HOLD_FRAMES = 3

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


def build_model(device):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()
    return model


def build_person_detector():
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


def clip_box(x, y, w, h, frame_w, frame_h, pad=0.06):
    px = int(w * pad)
    py = int(h * pad)

    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(frame_w, x + w + px)
    y2 = min(frame_h, y + h + py)
    return x1, y1, x2, y2


def infer_attributes(model, transform, person_bgr, device):
    rgb = cv2.cvtColor(person_bgr, cv2.COLOR_BGR2RGB)
    inp = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(inp)).squeeze(0).cpu().numpy()
    return probs


def person_text(probs):
    is_male = float(probs[0])
    if is_male >= THRESHOLD:
        text_1 = f"Male {is_male:.2f}"
    else:
        text_1 = f"Female {1.0 - is_male:.2f}"

    attrs = []
    for name, p in zip(CLASS_NAMES[1:], probs[1:]):
        attrs.append((name, float(p)))
    attrs.sort(key=lambda x: x[1], reverse=True)

    top_attrs = [f"{name}:{score:.2f}" for name, score in attrs[:2] if score >= THRESHOLD]
    text_2 = " | ".join(top_attrs) if top_attrs else "no-attr>=thr"
    return text_1, text_2


def resize_for_display(frame, display_width):
    h, w = frame.shape[:2]
    if w <= display_width:
        return frame
    ratio = display_width / float(w)
    new_h = int(h * ratio)
    return cv2.resize(frame, (display_width, new_h))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    model = build_model(device)
    detector = build_person_detector()

    transform = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
    ])

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        source_fps = 30.0

    cv2.namedWindow("Live Crowd Attributes", cv2.WINDOW_NORMAL)
    print("[INFO] Press 'q' to quit")
    print(f"[INFO] Source FPS: {source_fps:.1f} | Playback FPS: {PLAYBACK_FPS}")

    frame_idx = 0
    last_tracks = []
    frames_since_update = HOLD_FRAMES + 1
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        vis = frame.copy()

        if frame_idx % FRAME_SKIP == 0:
            rects, weights = detector.detectMultiScale(
                frame,
                winStride=(8, 8),
                padding=(8, 8),
                scale=1.05,
            )

            boxes = []
            confs = []
            for (x, y, w, h), score in zip(rects, weights):
                if (w * h) < MIN_BOX_AREA:
                    continue
                boxes.append([int(x), int(y), int(w), int(h)])
                confs.append(float(score))

            keep = cv2.dnn.NMSBoxes(boxes, confs, score_threshold=0.2, nms_threshold=0.4)

            current_tracks = []
            if len(keep) > 0:
                for idx in keep.flatten():
                    x, y, w, h = boxes[idx]
                    x1, y1, x2, y2 = clip_box(x, y, w, h, frame_w, frame_h)
                    person = frame[y1:y2, x1:x2]
                    if person.size == 0:
                        continue

                    probs = infer_attributes(model, transform, person, device)
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    best_match = None
                    best_dist = 1e9
                    for old in last_tracks:
                        ocx, ocy = old["center"]
                        dist = abs(cx - ocx) + abs(cy - ocy)
                        if dist < best_dist:
                            best_dist = dist
                            best_match = old

                    if best_match is not None and best_dist < 120:
                        smooth_probs = (
                            SMOOTH_ALPHA * probs + (1.0 - SMOOTH_ALPHA) * best_match["probs"]
                        )
                    else:
                        smooth_probs = probs

                    current_tracks.append({
                        "box": (x1, y1, x2, y2),
                        "center": (cx, cy),
                        "probs": smooth_probs,
                    })

            if current_tracks:
                last_tracks = current_tracks
                frames_since_update = 0
            else:
                frames_since_update += 1
        else:
            frames_since_update += 1

        if frames_since_update > HOLD_FRAMES:
            last_tracks = []

        for trk in last_tracks:
            x1, y1, x2, y2 = trk["box"]
            probs = trk["probs"]
            text_1, text_2 = person_text(probs)

            cv2.rectangle(vis, (x1, y1), (x2, y2), (50, 220, 50), 2)
            cv2.putText(vis, text_1, (x1, max(20, y1 - 28)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 230, 0), 2, cv2.LINE_AA)
            cv2.putText(vis, text_2, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)

        show = resize_for_display(vis, DISPLAY_WIDTH)
        cv2.imshow("Live Crowd Attributes", show)

        wait_ms = max(1, int(1000 / PLAYBACK_FPS))
        if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
