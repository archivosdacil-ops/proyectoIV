import sys
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "dataBicicletas.yaml"

# Uso: python yoloEntreno.py 150   o   python yoloEntreno.py 300
EPOCAS = int(sys.argv[1]) if len(sys.argv) > 1 else 150
NOMBRE = f"bicicletas_{EPOCAS}_completo"


def main():
  # Fine-tuning desde pesos preentrenados (no desde cero con .yaml)
  model = YOLO(str(BASE_DIR / "yolo26n.pt"))

  model.train(
      data=str(DATA_YAML),
      epochs=EPOCAS,
      patience=300,  # Evita que la parada temprana corte el entrenamiento
      imgsz=640,
      batch=8,
      project=str(BASE_DIR / "runs"),
      name=NOMBRE,
  )

  # Tras entrenar, model contiene los pesos de best.pt
  metrics = model.val(
      data=str(DATA_YAML),
      project=str(BASE_DIR / "runs"),
      name=f"val_{NOMBRE}",
  )
  print("Box(P):", metrics.box.mp)
  print("Recall:", metrics.box.mr)
  print("mAP50:", metrics.box.map50)
  print("mAP50-95:", metrics.box.map)


if __name__ == "__main__":
  main()
