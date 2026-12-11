# Efecto de la marca de agua en los finalistas

Resultado del diagnóstico de `notebooks/13_marca_de_agua_efecto.ipynb` para los dos modelos que
pasaron al test: **ResNet50 con fine-tuning (umbral 0,5)** y **YOLO26n con la red completa (umbral
0,25)**. El diseño de las pruebas está en el notebook y en `pdi_tp/marca_de_agua.py`. Las demás
corridas (las otras CNN, YOLOv8n y YOLO11n) no se midieron.

Importa porque el test de Kingston también es de Google Maps: el detector encuentra la marca en 18
de sus 200 imágenes.

## Cómo se corrió

- 11/12/2026, en local (CPU), con las mismas celdas del notebook 13: detector sobre las 900
  imágenes, `marca_de_agua.armar_pruebas(semilla=42)`, predicción de originales y modificadas y
  `marca_de_agua.efecto` (2.000 remuestreos, semilla 42).
- Pesos de Drive: `resultados/resnet50/imagenet_finetuning/mejor.keras` y
  `resultados/yolo26n/coco_completo/modelo.pt` (receta de su `config.json`: `imgsz` 640, `conf`
  0,001, `iou` 0,7, `max_det` 300).
- Entornos: Python 3.13.5; TensorFlow 2.21.0 y Keras 3.15.1 para ResNet50; Ultralytics 8.4.184 y
  PyTorch 2.15.0 para YOLO26n. Código del repo en el commit `a9664ed`.
- **Control de carga:** las predicciones de las 154 imágenes originales de val que entran en las
  pruebas coinciden con `predicciones_val.csv` de cada corrida (diferencia máxima 0,0000 en los
  dos modelos, tolerancia 0,01).

## Resultado

El **efecto** es el cambio medio con la franja con marca menos el cambio medio con la franja de
control, en la probabilidad (en YOLO, el puntaje de la caja más confiable). En **pegar** las
mismas imágenes reciben las dos franjas y el intervalo es pareado; en **tapar** los grupos son
imágenes distintas. Si el modelo usa la marca como «sin paneles», el efecto es negativo en pegar y
positivo en tapar.

| Modelo · umbral | Prueba | Imágenes (con marca / control) | Cambio con marca | Cambio control | Efecto [IC 95 %] | Predicciones que cambian |
|---|---|---|---|---|---|---|
| ResNet50 · 0,5 | **pegar · val** | 131 / 131 | −0,021 | −0,030 | **+0,009** [+0,002; +0,018] | 4 / 4 |
| YOLO26n · 0,25 | **pegar · val** | 131 / 131 | −0,046 | −0,035 | **−0,011** [−0,025; +0,002] | 7 / 7 |
| ResNet50 · 0,5 | tapar · val | 9 / 14 | −0,016 | −0,030 | +0,014 [−0,026; +0,050] | 0 / 0 |
| YOLO26n · 0,25 | tapar · val | 9 / 14 | +0,018 | −0,000 | +0,019 [−0,020; +0,067] | 0 / 1 |
| ResNet50 · 0,5 | tapar · train | 40 / 109 | −0,031 | −0,024 | −0,007 [−0,072; +0,043] | 2 / 1 |
| YOLO26n · 0,25 | tapar · train | 40 / 109 | +0,009 | −0,014 | +0,023 [+0,002; +0,048] | 1 / 5 |

## Lectura

Según el criterio del notebook (intervalo que excluye el cero en la dirección esperada **y**
predicciones que cambian más que en el control), **ninguno de los dos finalistas usa la marca**:

- En pegar, la prueba principal, el efecto de ResNet50 es positivo, al revés de lo esperado, y el
  de YOLO26n tiene un intervalo que incluye el cero. En los dos, la franja con marca cambia las
  mismas predicciones que la de control: lo que mueve esas predicciones es tocar la franja.
- En tapar sobre val hay solo 9 imágenes con marca y los intervalos incluyen el cero.
- En tapar sobre train, YOLO26n da +0,023 con un intervalo que excluye el cero, pero tapar la marca
  cambia 1 predicción contra 5 del control, y son imágenes que el modelo ya vio al entrenar.

Val también eligió los checkpoints; eso no cambia la prueba, que compara el mismo modelo con y sin
marca.

## Reproducir

Correr el notebook 13 con `FAMILIA = "clasificadores"` para ResNet50. Para YOLO26n la sesión
necesita `requirements-yolo26.txt` (Ultralytics 8.4.184): con la 8.3.221 de
`requirements-detection.txt` el modelo carga, pero predice otras cajas.
