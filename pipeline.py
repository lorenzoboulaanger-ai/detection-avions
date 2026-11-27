import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision import models, transforms
from ultralytics import YOLO

DET_WEIGHTS = Path("runs/detect/avions/weights/best.pt")
CLS_WEIGHTS = Path("models/classifier.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_models(det_path: Path = DET_WEIGHTS, cls_path: Path = CLS_WEIGHTS):
    detector = YOLO(str(det_path))
    ckpt = torch.load(cls_path, map_location=DEVICE)
    clf = models.resnet18()
    clf.fc = nn.Linear(clf.fc.in_features, len(ckpt["classes"]))
    clf.load_state_dict(ckpt["state_dict"])
    clf.to(DEVICE).eval()
    return detector, clf, ckpt["classes"]


@torch.no_grad()
def predict(image: Image.Image, detector, clf, classes, conf: float = 0.25, pad: float = 0.15):
    """Retourne une liste de dicts : box (x1,y1,x2,y2), det_conf, label, cls_conf."""
    res = detector.predict(image, conf=conf, imgsz=1024, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().tolist()
    scores = res.boxes.conf.cpu().tolist()
    if not boxes:
        return []
    crops = []
    for x1, y1, x2, y2 in boxes:
        m = int(pad * max(x2 - x1, y2 - y1))
        crops.append(_tf(image.crop((x1 - m, y1 - m, x2 + m, y2 + m))))
    probs = torch.softmax(clf(torch.stack(crops).to(DEVICE)), dim=1).cpu()
    conf_cls, idx = probs.max(1)
    return [
        {"box": tuple(b), "det_conf": s, "label": classes[i], "cls_conf": c.item()}
        for b, s, i, c in zip(boxes, scores, idx.tolist(), conf_cls)
    ]


def draw(image: Image.Image, detections) -> Image.Image:
    out = image.copy()
    d = ImageDraw.Draw(out)
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        d.rectangle((x1, y1, x2, y2), outline="red", width=3)
        d.text((x1, max(0, y1 - 12)), f"{det['label']} {det['cls_conf']:.0%}", fill="yellow")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="dossier d'images de test")
    p.add_argument("--output", default="outputs")
    p.add_argument("--conf", type=float, default=0.25)
    a = p.parse_args()

    detector, clf, classes = load_models()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(Path(a.input).iterdir())
             if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"} and not f.name.startswith("._")]

    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "xmin", "ymin", "xmax", "ymax", "label", "det_conf", "cls_conf"])
        for f in files:
            img = Image.open(f).convert("RGB")
            dets = predict(img, detector, clf, classes, a.conf)
            draw(img, dets).save(out / f"{f.stem}_annote.png")
            for d in dets:
                w.writerow([f.name, *[round(v) for v in d["box"]], d["label"],
                            f"{d['det_conf']:.3f}", f"{d['cls_conf']:.3f}"])
            print(f"{f.name}: {len(dets)} avion(s)")
    print("Images annotées + predictions.csv dans", out)


if __name__ == "__main__":
    main()