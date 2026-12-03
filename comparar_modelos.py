from pathlib import Path
import time
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
CARPETA_PRUEBAS = BASE_DIR / "pruebas_3_imgs"
MODELOS = ["yolo26n.pt", "yolo26s.pt", "yolo11n.pt"]

imagenes = sorted([
    p
    for p in CARPETA_PRUEBAS.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
])

if not imagenes:
  raise FileNotFoundError(
      f"Pon al menos 3 imágenes en: {CARPETA_PRUEBAS}"
  )

for nombre_modelo in MODELOS:
  print(f"\n=== Probando {nombre_modelo} ===")
  model = YOLO(nombre_modelo)

  t_inicio = time.perf_counter()
  resultados = model.predict(
      source=[str(img) for img in imagenes],
      conf=0.25,
      save=True,
      project=str(BASE_DIR / "runs" / "comparativa_base"),
      name=Path(nombre_modelo).stem,
      verbose=False,
  )
  t_total = time.perf_counter() - t_inicio

  media_ms = (t_total / len(imagenes)) * 1000
  total_cajas = sum(len(r.boxes) for r in resultados)
  print(f"Tiempo total: {t_total:.2f} s ({media_ms:.1f} ms/imagen)")
  print(f"Total detecciones: {total_cajas}")

  for r in resultados:
    clases_detectadas = [
        f"{model.names[int(box.cls[0])]} ({float(box.conf[0]):.2f})"
        for box in r.boxes
    ]
    print(f"  - {Path(r.path).name}: {clases_detectadas}")