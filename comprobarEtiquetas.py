from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent
# Cambiar a "test" para revisar las etiquetas de test
CONJUNTO = "train"
carpeta_imagenes = BASE_DIR / CONJUNTO / "images"
carpeta_labels = BASE_DIR / CONJUNTO / "labels"
carpeta_salida = BASE_DIR / "revision_etiquetas" / CONJUNTO
carpeta_salida.mkdir(parents=True, exist_ok=True)

EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
nombres_clase = {0: "bicycle"}

imagenes = [
    p for p in carpeta_imagenes.iterdir() if p.suffix.lower() in EXTENSIONES
]

for ruta_img in sorted(imagenes):
  img = cv2.imread(str(ruta_img))
  if img is None:
    print(f"No se pudo leer: {ruta_img.name}")
    continue

  alto, ancho = img.shape[:2]
  ruta_txt = carpeta_labels / f"{ruta_img.stem}.txt"

  if ruta_txt.exists():
    lineas = [
        line.strip()
        for line in ruta_txt.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for linea in lineas:
      partes = linea.split()
      if len(partes) != 5:
        print(f"Línea mal formada en {ruta_txt.name}: {linea}")
        continue

      cls_id = int(float(partes[0]))
      x_c, y_c, w, h = map(float, partes[1:])

      # Convertir coordenadas normalizadas YOLO a píxeles
      x1 = int((x_c - w / 2) * ancho)
      y1 = int((y_c - h / 2) * alto)
      x2 = int((x_c + w / 2) * ancho)
      y2 = int((y_c + h / 2) * alto)

      # Recortar límites dentro de la imagen
      x1, y1 = max(0, x1), max(0, y1)
      x2, y2 = min(ancho - 1, x2), min(alto - 1, y2)

      etiqueta = nombres_clase.get(cls_id, f"clase_{cls_id}")
      cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
      cv2.putText(
          img,
          etiqueta,
          (x1, max(20, y1 - 8)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.6,
          (0, 255, 0),
          2,
      )

  cv2.imwrite(str(carpeta_salida / ruta_img.name), img)

print(f"Imágenes de revisión guardadas en: {carpeta_salida}")