import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def valid_file(path: str) -> bool:
    """Ignore les fichiers parasites macOS (._xxx.jpg) qui ne sont pas de vraies images."""
    name = Path(path).name
    return not name.startswith("._") and name.lower().endswith(IMG_EXT)


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total / n, correct / n


def evaluate(model, ds, classes, device, batch, title, out_dir):
    dl = DataLoader(ds, batch, num_workers=2)
    ys, ps = [], []
    model.eval()
    with torch.no_grad():
        for x, y in dl:
            ps += model(x.to(device)).argmax(1).cpu().tolist()
            ys += [classes.index(ds.classes[t]) for t in y.tolist()]
    labels = list(range(len(classes)))
    print(f"\n=== {title} ===")
    print(classification_report(ys, ps, labels=labels, target_names=classes, zero_division=0))
    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay(confusion_matrix(ys, ps, labels=labels), display_labels=classes).plot(
        ax=ax, xticks_rotation=45, colorbar=False
    )
    fig.tight_layout()
    fig.savefig(Path(out_dir) / f"confusion_matrix_{title}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/crops")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--freeze-epochs", type=int, default=3, help="époques avec backbone gelé")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="models")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device :", device)

    # Data augmentation : un avion vu de dessus peut avoir n'importe quelle orientation
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    root = Path(a.data)
    train_ds = datasets.ImageFolder(root / "train", train_tf, is_valid_file=valid_file)
    val_ds = datasets.ImageFolder(root / "val", val_tf, is_valid_file=valid_file)
    if train_ds.classes != val_ds.classes:
        raise SystemExit(f"Classes différentes : train {train_ds.classes} / val {val_ds.classes}")
    classes = train_ds.classes
    print(f"{len(classes)} classes, {len(train_ds)} images train, {len(val_ds)} images val")
    train_dl = DataLoader(train_ds, a.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, a.batch, num_workers=2)

    # Transfer learning : ResNet18 pré-entraîné (ImageNet), dernière couche remplacée
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    def freeze_backbone(freeze: bool):
        for name, prm in model.named_parameters():
            if not name.startswith("fc."):
                prm.requires_grad = not freeze

    freeze_backbone(True)
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=a.lr)

    Path(a.out).mkdir(exist_ok=True)
    best = 0.0
    for epoch in range(1, a.epochs + 1):
        if epoch == a.freeze_epochs + 1:  # fine-tuning complet, lr plus faible
            freeze_backbone(False)
            optimizer = torch.optim.Adam(model.parameters(), lr=a.lr / 10)
        tl, ta = run_epoch(model, train_dl, criterion, device, optimizer)
        vl, va = run_epoch(model, val_dl, criterion, device)
        print(f"Epoch {epoch:02d}/{a.epochs}  train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f}")
        if va > best:
            best = va
            torch.save({"state_dict": model.state_dict(), "classes": classes}, Path(a.out) / "classifier.pt")

    ckpt = torch.load(Path(a.out) / "classifier.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    evaluate(model, val_ds, classes, device, a.batch, "val", a.out)
    if (root / "test").is_dir():
        test_ds = datasets.ImageFolder(root / "test", val_tf, is_valid_file=valid_file)
        evaluate(model, test_ds, classes, device, a.batch, "test", a.out)
    print("Meilleure accuracy val :", f"{best:.3f}", "| modèle :", Path(a.out) / "classifier.pt")


if __name__ == "__main__":
    main()