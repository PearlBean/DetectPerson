import argparse

import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image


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
    parser = argparse.ArgumentParser(description="Test pedestrian attributes on crowded videos")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--model", type=str, default="best_model2.pth", help="Path to trained model")
    parser.add_argument("--out", type=str, default="", help="Optional output video path")
    parser.add_argument(
        "--codec",
        type=str,
        default="auto",
        help="Output codec: auto, mp4v, xvid, mjpg",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold")
    parser.add_argument("--gender-threshold", type=float, default=0.5, help="Gender threshold")
    parser.add_argument(
        "--gender-uncertain",
        type=float,
        default=0.12,
        help="Uncertain margin around gender threshold",
    )
    parser.add_argument("--frame-skip", type=int, default=1, help="Run inference every N frames")
    parser.add_argument("--min-box-area", type=int, default=5000, help="Ignore too small boxes")
    parser.add_argument("--min-box-height", type=int, default=120, help="Ignore too short person boxes")
    parser.add_argument("--max-persons", type=int, default=8, help="Draw only top-N largest persons")
    parser.add_argument("--top-attrs", type=int, default=4, help="Maximum number of attributes to display")
    parser.add_argument("--smooth-alpha", type=float, default=0.45, help="EMA smoothing for probabilities")
    parser.add_argument("--hold-frames", type=int, default=4, help="Keep last tracks for N frames")
    parser.add_argument("--playback-fps", type=float, default=10.0, help="Preview FPS when display is on")
    parser.add_argument("--font-scale", type=float, default=0.75, help="Overlay font scale")
    parser.add_argument("--no-display", action="store_true", help="Disable preview window")
    return parser.parse_args()


def build_model(model_path, device):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model


def pick_fourcc(out_path, codec):
    codec_key = codec.strip().lower()

    if codec_key == "mp4v":
        return cv2.VideoWriter_fourcc(*"mp4v")
    if codec_key == "xvid":
        return cv2.VideoWriter_fourcc(*"XVID")
    if codec_key == "mjpg":
        return cv2.VideoWriter_fourcc(*"MJPG")

    ext = out_path.lower().rsplit(".", 1)[-1] if "." in out_path else ""
    if ext == "avi":
        return cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter_fourcc(*"mp4v")


def build_person_detector():
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


def infer_attributes(model, transform, person_bgr, device):
    rgb = cv2.cvtColor(person_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    inp = transform(pil).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(inp)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
    return probs


def person_summary_text(probs, threshold, gender_threshold, gender_uncertain, top_attrs):
    is_male = float(probs[0])
    lower = max(0.0, gender_threshold - gender_uncertain)
    upper = min(1.0, gender_threshold + gender_uncertain)

    if is_male < lower:
        gender = "Female"
        gender_score = 1.0 - is_male
    elif is_male > upper:
        gender = "Male"
        gender_score = is_male
    else:
        gender = "Unknown"
        gender_score = 1.0 - abs(is_male - gender_threshold) / max(gender_uncertain, 1e-6)

    attrs = []
    for name, p in zip(CLASS_NAMES[1:], probs[1:]):
        attrs.append((name, float(p)))

    attrs.sort(key=lambda x: x[1], reverse=True)
    attr_texts = [f"{name}:{score:.2f}" for name, score in attrs if score >= threshold]
    if top_attrs > 0:
        attr_texts = attr_texts[:top_attrs]

    text_1 = f"{gender} {gender_score:.2f}"
    if not attr_texts:
        return text_1, ["no-attr>=thr"]

    lines = []
    current = []
    for item in attr_texts:
        current.append(item)
        if len(current) == 2:
            lines.append(" | ".join(current))
            current = []
    if current:
        lines.append(" | ".join(current))

    return text_1, lines


def draw_label(vis, x1, y1, x2, text_1, detail_lines, font_scale):
    font = cv2.FONT_HERSHEY_SIMPLEX
    th_main = 2
    th_sub = 1

    (w1, h1), _ = cv2.getTextSize(text_1, font, font_scale, th_main)
    sub_scale = max(0.5, font_scale * 0.75)
    detail_sizes = [cv2.getTextSize(line, font, sub_scale, th_sub)[0] for line in detail_lines]
    max_detail_w = max((size[0] for size in detail_sizes), default=0)
    detail_h = max((size[1] for size in detail_sizes), default=0)
    box_w = max(w1, max_detail_w) + 16
    box_h = h1 + len(detail_lines) * (detail_h + 6) + 16

    lx1 = max(0, x1)
    ly1 = max(0, y1 - box_h - 6)
    lx2 = min(vis.shape[1] - 1, lx1 + box_w)
    ly2 = min(vis.shape[0] - 1, ly1 + box_h)

    cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (0, 0, 0), -1)
    cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (60, 60, 60), 1)

    cv2.putText(vis, text_1, (lx1 + 8, ly1 + h1 + 2), font, font_scale,
                (50, 230, 50), th_main, cv2.LINE_AA)
    base_y = ly1 + h1 + 8
    for idx, line in enumerate(detail_lines):
        line_y = base_y + (idx + 1) * (detail_h + 4)
        cv2.putText(vis, line, (lx1 + 8, line_y), font, sub_scale,
                    (245, 245, 245), th_sub, cv2.LINE_AA)


def clip_box(x, y, w, h, frame_w, frame_h, pad=0.06):
    px = int(w * pad)
    py = int(h * pad)

    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(frame_w, x + w + px)
    y2 = min(frame_h, y + h + py)
    return x1, y1, x2, y2


def main():
    args = parse_args()

    if args.frame_skip < 1:
        raise ValueError("--frame-skip must be >= 1")
    if args.max_persons < 1:
        raise ValueError("--max-persons must be >= 1")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Loading model: {args.model}")

    model = build_model(args.model, device)
    detector = build_person_detector()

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
        fourcc = pick_fourcc(args.out, args.codec)
        writer = cv2.VideoWriter(args.out, fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(
                f"Cannot open writer for output: {args.out}. Try --codec xvid and .avi output"
            )
        print(f"[INFO] Saving output to: {args.out}")

    if args.no_display:
        print("[INFO] Running in no-display mode")
    else:
        print(f"[INFO] Press 'q' to quit | Preview FPS: {args.playback_fps:.1f}")

    frame_idx = 0
    last_tracks = []
    stale_count = args.hold_frames + 1
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        vis = frame.copy()

        if frame_idx % args.frame_skip == 0:
            rects, weights = detector.detectMultiScale(
                frame,
                winStride=(8, 8),
                padding=(8, 8),
                scale=1.05,
            )

            boxes = []
            confs = []
            for (x, y, w, h), score in zip(rects, weights):
                if (w * h) < args.min_box_area:
                    continue
                if h < args.min_box_height:
                    continue
                boxes.append([int(x), int(y), int(w), int(h)])
                confs.append(float(score))

            keep = cv2.dnn.NMSBoxes(boxes, confs, score_threshold=0.2, nms_threshold=0.4)

            current_tracks = []
            if len(keep) > 0:
                # ưu tiên người lớn/gần để chữ rõ hơn
                selected = sorted(
                    keep.flatten().tolist(),
                    key=lambda i: boxes[i][2] * boxes[i][3],
                    reverse=True,
                )[:args.max_persons]

                for idx in selected:
                    x, y, w, h = boxes[idx]
                    x1, y1, x2, y2 = clip_box(x, y, w, h, width, height)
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

                    if best_match is not None and best_dist < 140:
                        smooth_probs = args.smooth_alpha * probs + (1.0 - args.smooth_alpha) * best_match["probs"]
                    else:
                        smooth_probs = probs

                    current_tracks.append({
                        "box": (x1, y1, x2, y2),
                        "center": (cx, cy),
                        "probs": smooth_probs,
                    })

            if current_tracks:
                last_tracks = current_tracks
                stale_count = 0
            else:
                stale_count += 1
        else:
            stale_count += 1

        if stale_count > args.hold_frames:
            last_tracks = []

        for trk in last_tracks:
            x1, y1, x2, y2 = trk["box"]
            text_1, detail_lines = person_summary_text(
                trk["probs"], args.threshold, args.gender_threshold, args.gender_uncertain, args.top_attrs
            )

            cv2.rectangle(vis, (x1, y1), (x2, y2), (50, 220, 50), 2)
            draw_label(vis, x1, y1, x2, text_1, detail_lines, args.font_scale)

        if not args.no_display:
            cv2.imshow("Crowd Attribute Test", vis)

        if writer is not None:
            writer.write(vis)

        if not args.no_display:
            wait_ms = max(1, int(1000 / max(args.playback_fps, 1.0)))
            if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
