import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def is_junk(p: Path) -> bool:
    return p.name.startswith("._") or p.name == ".DS_Store"


def parse_xml(xml_path: Path):
    """Retourne [(classe, xmin, ymin, xmax, ymax), ...] pour un fichier VOC."""
    root = ET.parse(xml_path).getroot()
    objs = []
    for o in root.iter("object"):
        name = (o.findtext("name") or "").strip()
        bb = o.find("bndbox")
        if not name or bb is None:
            continue
        try:
            x1, y1, x2, y2 = (int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (TypeError, ValueError):
            continue
        objs.append((name.replace("/", "_").replace(" ", "_"), x1, y1, x2, y2))
    return objs


def find_image(img_dir: Path, stem: str):
    for ext in IMG_EXT:
        for cand in (img_dir / f"{stem}{ext}", img_dir / f"{stem}{ext.upper()}"):
            if cand.exists():
                return cand
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset", help="dossier contenant annotations/ et images/")
    p.add_argument("--out", default="data")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--pad", type=float, default=0.15, help="marge autour de l'avion (fraction)")
    p.add_argument("--no-crops", action="store_true", help="ne pas générer les vignettes (déjà fournies)")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    ann_dir, img_dir, out = Path(a.data) / "annotations", Path(a.data) / "images", Path(a.out)
    xmls = sorted(f for f in ann_dir.glob("*.xml") if not is_junk(f))
    if not xmls:
        raise SystemExit(f"Aucun XML trouvé dans {ann_dir}")

    # --- Étape 1 : analyse du corpus ---
    data, counts, widths = {}, Counter(), []
    for x in xmls:
        img = find_image(img_dir, x.stem)
        objs = parse_xml(x)
        if img is None or not objs:
            continue
        data[x.stem] = (img, objs)
        counts.update(o[0] for o in objs)
        widths += [o[3] - o[1] for o in objs]
    print(f"{len(data)} images exploitables, {sum(counts.values())} avions")
    print("Répartition par modèle :", dict(sorted(counts.items(), key=lambda kv: -kv[1])))
    print(f"Largeur des boîtes : min {min(widths)} px, max {max(widths)} px, moyenne {sum(widths)/len(widths):.0f} px")

    # --- Split par IMAGE (pas de fuite train/val) ---
    stems = sorted(data)
    random.Random(a.seed).shuffle(stems)
    n_val = int(len(stems) * a.val_ratio)
    split = {s: ("val" if i < n_val else "train") for i, s in enumerate(stems)}

    # --- Étape 2 : crops + labels YOLO ---
    for stem in tqdm(stems, desc="Génération"):
        src, objs = data[stem]
        im = Image.open(src).convert("RGB")
        W, H = im.size
        s = split[stem]
        yimg, ylab = out / "yolo" / "images" / s, out / "yolo" / "labels" / s
        yimg.mkdir(parents=True, exist_ok=True)
        ylab.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, yimg / src.name)

        lines = []
        for i, (label, x1, y1, x2, y2) in enumerate(objs):
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            w, h = x2 - x1, y2 - y1
            if w < 4 or h < 4:
                continue
            lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {w / W:.6f} {h / H:.6f}")
            if not a.no_crops:
                m = int(a.pad * max(w, h))
                cdir = out / "crops" / s / label
                cdir.mkdir(parents=True, exist_ok=True)
                im.crop((x1 - m, y1 - m, x2 + m, y2 + m)).save(cdir / f"{stem}_{i}.png")
        (ylab / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    (out / "yolo" / "data.yaml").write_text(
        f"path: {(out / 'yolo').resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: avion\n",
        encoding="utf-8",
    )
    print("OK -> vignettes :", out / "crops", "| YOLO :", out / "yolo")


if __name__ == "__main__":
    main()