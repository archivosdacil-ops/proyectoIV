import sys
from pathlib import Path
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent


# Uso: python evaluar_y_probar.py 150   o   python evaluar_y_probar.py 300
EPOCAS = int(sys.argv[1]) if len(sys.argv) > 1 else 150
PESOS_ENTRENADOS = (
    BASE_DIR / "runs" / f"bicicletas_{EPOCAS}_completo" / "weights" / "best.pt"
)
CARPETA_TEST_EXTERNO = BASE_DIR / "test" / "images"


if not PESOS_ENTRENADOS.exists():
  raise FileNotFoundError(f"No se encontró el modelo en: {PESOS_ENTRENADOS}")


model = YOLO(str(PESOS_ENTRENADOS))


# 1. Métricas de evaluación
metrics = model.val(data=str(BASE_DIR / "dataBicicletas.yaml"), workers=0)
print("=== Resumen de métricas para el informe ===")
print(f"Box(P):   {metrics.box.mp:.4f}")
print(f"Recall:   {metrics.box.mr:.4f}")
print(f"mAP50:    {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")


# 2. Predicciones visuales en imágenes de prueba
if CARPETA_TEST_EXTERNO.exists():
  model.predict(
      source=str(CARPETA_TEST_EXTERNO),
      conf=0.25,
      save=True,
      project=str(BASE_DIR / "runs" / "predicciones_test"),
      name=PESOS_ENTRENADOS.parent.parent.name,
  )
  print("Imágenes predichas guardadas en runs/predicciones_test/")