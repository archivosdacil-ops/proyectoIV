# Prueba los modelos con nuestras fotos (sin etiquetar) y guarda las detecciones.
# Ejecutar desde la carpeta PracticaIV: python pruebas_fotos_propias/probar_fotos_propias.py
import csv, glob, os
from ultralytics import YOLO

CARPETA = "pruebas_fotos_propias"
FOTOS = sorted(glob.glob(os.path.join(CARPETA, "fotos", "*.jpeg")))
SALIDA = os.path.join(CARPETA, "resultados")

# En el modelo original solo miramos la clase 1 de COCO (bicycle)
MODELOS = {
    "yolo26n_original": ("yolo26n.pt", [1]),
    "best150": ("runs/bicicletas_150_completo/weights/best.pt", None),
    "last150": ("runs/bicicletas_150_completo/weights/last.pt", None),
    "best300": ("runs/bicicletas_300_completo/weights/best.pt", None),
    "last300": ("runs/bicicletas_300_completo/weights/last.pt", None),
}

filas = []
for nombre, (pesos, clases) in MODELOS.items():
    modelo = YOLO(pesos)
    os.makedirs(os.path.join(SALIDA, nombre), exist_ok=True)
    for foto in FOTOS:
        r = modelo.predict(foto, conf=0.25, classes=clases, verbose=False)[0]
        r.save(filename=os.path.join(SALIDA, nombre, os.path.basename(foto)))
        if len(r.boxes) == 0:
            filas.append([nombre, os.path.basename(foto), "", "", "", "", ""])
        for caja in r.boxes:
            x1, y1, x2, y2 = [round(v) for v in caja.xyxy[0].tolist()]
            filas.append([nombre, os.path.basename(foto), round(float(caja.conf), 3), x1, y1, x2, y2])

with open(os.path.join(SALIDA, "detecciones.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["modelo", "imagen", "confianza", "x1", "y1", "x2", "y2"])
    w.writerows(filas)
print("Resultados guardados en", SALIDA)
