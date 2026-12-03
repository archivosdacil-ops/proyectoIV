from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
carpeta_imagenes = BASE_DIR / "train/images"
carpeta_labels = BASE_DIR / "train/labels"
carpeta_labels.mkdir(parents=True, exist_ok=True)

if not carpeta_imagenes.exists():
  raise FileNotFoundError(f"No existe la carpeta de imágenes: {carpeta_imagenes}")

model = YOLO("yolo26m.pt")

# Clase 1 en COCO corresponde a "bicycle"
resultados = model.predict(
    source=str(carpeta_imagenes),
    classes=[1],
    conf=0.35,
    save=False,
)

for r in resultados:
  ruta_img = Path(r.path)
  ruta_txt = carpeta_labels / f"{ruta_img.stem}.txt"

  lineas = []
  for box in r.boxes:
    x_c, y_c, w, h = box.xywhn[0].tolist()
    # Remapea la clase 1 de COCO a la clase 0 (bicycle) de tu dataset
    lineas.append(f"0 {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")

  ruta_txt.write_text("\n".join(lineas) + ("\n" if lineas else ""), encoding="utf-8")

print(f"Etiquetas generadas en: {carpeta_labels}")