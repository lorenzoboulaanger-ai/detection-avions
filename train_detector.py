import argparse

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/yolo/data.yaml")
    p.add_argument("--weights", default="yolov8n.pt", help="yolov8s.pt / yolov8m.pt si GPU")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=1024, help="grand : avions petits sur images satellites")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()

    model = YOLO(a.weights)  # transfer learning : poids pré-entraînés
    model.train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        workers=a.workers,
        name="avions",
        exist_ok=True,
        flipud=0.5,
        degrees=180,
    )
    m = model.val()
    print(f"Précision {m.box.mp:.3f} | Rappel {m.box.mr:.3f} | mAP50 {m.box.map50:.3f} | mAP50-95 {m.box.map:.3f}")


if __name__ == "__main__":
    main()