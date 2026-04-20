import argparse

import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise RuntimeError(
        "Missing dependency 'ultralytics'. Install it with: pip install ultralytics"
    ) from exc


NUM_CLASSES = 8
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


def parse_args():
    parser = argparse.ArgumentParser(description="Crowd video attribute inference with YOLO person detector")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--model", type=str, default="best_model_crowd.pth", help="Path to crowd-trained attribute model")
    parser.add_argument("--detector", type=str, default="yolov8n.pt", help="YOLO detector weights")
    parser.add_argument("--out", type=str, default="", help="Optional output video")
    parser.add_argument("--threshold", type=float, default=0.6, help="Attribute threshold")
    parser.add_argument("--gender-uncertain", type=float, default=0.15, help="Margin around 0.5 for unknown gender")
    parser.add_argument("--conf", type=float, default=0.3, help="YOLO confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IOU threshold")
    parser.add_argument("--max-persons", type=int, default=8, help="Maximum persons per frame")
    parser.add_argument("--min-box-height", type=int, default=120, help="Minimum person box height")
    parser.add_argument("--font-scale", type=float, default=0.8, help="Overlay font scale")
    parser.add_argument("--codec", type=str, default="mp4v", help="Output codec: mp4v, xvid, mjpg")
    parser.add_argument("--no-display", action="store_true", help="Disable preview window")
    return parser.parse_args()


def pick_fourcc(codec):
    codec = codec.strip().lower()
    if codec == "xvid":
        return cv2.VideoWriter_fourcc(*"XVID")
    if codec == "mjpg":
        return cv2.VideoWriter_fourcc(*"MJPG")
    return cv2.VideoWriter_fourcc(*"mp4v")


def build_attr_model(model_path, device):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model


def infer_attributes(model, transform, person_bgr, device):
    rgb = cv2.cvtColor(person_bgr, cv2.COLOR_BGR2RGB)
    inp = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(inp)).squeeze(0).cpu().numpy()
    return probs


def summarize_person(probs, threshold, gender_uncertain):
    is_male = float(probs[0])
    lower = 0.5 - gender_uncertain
    upper = 0.5 + gender_uncertain

    if is_male < lower:
        gender = f"Female {1.0 - is_male:.2f}"
    elif is_male > upper:
        gender = f"Male {is_male:.2f}"
    else:
        gender = f"Unknown {1.0 - abs(is_male - 0.5) / max(gender_uncertain, 1e-6):.2f}"

    attrs = []
    for name, prob in zip(CLASS_NAMES[1:], probs[1:]):
        if float(prob) >= threshold:
            attrs.append((name, float(prob)))
    attrs.sort(key=lambda item: item[1], reverse=True)
    detail = [f"{name}:{score:.2f}" for name, score in attrs[:4]]
    if not detail:
        detail = ["no-attr>=thr"]
    return gender, detail


def draw_label(frame, box, main_text, detail_lines, font_scale):
    x1, y1, x2, y2 = box
    font = cv2.FONT_HERSHEY_SIMPLEX
    main_th = 2
    sub_scale = max(0.5, font_scale * 0.72)

    main_size = cv2.getTextSize(main_text, font, font_scale, main_th)[0]
    detail_sizes = [cv2.getTextSize(line, font, sub_scale, 1)[0] for line in detail_lines]
    max_w = max([main_size[0]] + [size[0] for size in detail_sizes]) + 14
    line_h = max([main_size[1]] + [size[1] for size in detail_sizes]) + 6
    box_h = line_h * (1 + len(detail_lines)) + 8

    lx1 = max(0, x1)
    ly1 = max(0, y1 - box_h - 6)
    lx2 = min(frame.shape[1] - 1, lx1 + max_w)
    ly2 = min(frame.shape[0] - 1, ly1 + box_h)

    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 0, 0), -1)
    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (50, 50, 50), 1)
    cv2.putText(frame, main_text, (lx1 + 7, ly1 + line_h), font, font_scale, (50, 230, 50), main_th, cv2.LINE_AA)

    for idx, line in enumerate(detail_lines, start=1):
        y = ly1 + line_h * (idx + 1)
        cv2.putText(frame, line, (lx1 + 7, y), font, sub_scale, (245, 245, 245), 1, cv2.LINE_AA)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 220, 50), 2)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Attribute model: {args.model}")
    print(f"[INFO] Detector: {args.detector}")

    attr_model = build_attr_model(args.model, device)
    detector = YOLO(args.detector)
    transform = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
    ])

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    writer = None
    if args.out:
        writer = cv2.VideoWriter(args.out, pick_fourcc(args.codec), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open writer for output: {args.out}")
        print(f"[INFO] Saving output to: {args.out}")

    if args.no_display:
        print("[INFO] Running in no-display mode")
    else:
        print("[INFO] Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        vis = frame.copy()
        result = detector.predict(frame, verbose=False, conf=args.conf, iou=args.iou, classes=[0])[0]

        persons = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            if (y2 - y1) < args.min_box_height:
                continue
            persons.append((x1, y1, x2, y2, float(box.conf[0])))

        persons.sort(key=lambda item: (item[3] - item[1]) * (item[2] - item[0]), reverse=True)
        persons = persons[:args.max_persons]

        for x1, y1, x2, y2, _ in persons:
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)
            person = frame[y1:y2, x1:x2]
            if person.size == 0:
                continue

            probs = infer_attributes(attr_model, transform, person, device)
            main_text, detail_lines = summarize_person(probs, args.threshold, args.gender_uncertain)
            draw_label(vis, (x1, y1, x2, y2), main_text, detail_lines, args.font_scale)

        if writer is not None:
            writer.write(vis)

        if not args.no_display:
            cv2.imshow("Crowd Attributes YOLO", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
