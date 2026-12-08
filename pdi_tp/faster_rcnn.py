"""Conversión de cajas y salidas para Faster R-CNN (torchvision), sin importar PyTorch.

El derivado de `deteccion.preparar_dataset` guarda las cajas en formato YOLO (xc, yc, w, h
normalizados). torchvision usa esquinas en píxeles (x1, y1, x2, y2) y la clase 0 para el fondo,
así que `panel` pasa a ser la clase 1 dentro del modelo. Las cajas que se guardan en
`cajas_val.csv` vuelven al formato YOLO con clase 0, igual que en los detectores YOLO, para que
`deteccion.map_cajas` las mida de la misma manera.
"""
import numpy as np

CLASE_PANEL = 1  # índice de `panel` dentro de torchvision (0 es fondo)


def a_esquinas(cajas_xywhn, ancho: int, alto: int) -> np.ndarray:
    """(n, 4) xc, yc, w, h normalizadas → (n, 4) x1, y1, x2, y2 en píxeles, recortadas a la imagen."""
    c = np.asarray(cajas_xywhn, dtype=float).reshape(-1, 4)
    esquinas = np.stack([(c[:, 0] - c[:, 2] / 2) * ancho, (c[:, 1] - c[:, 3] / 2) * alto,
                         (c[:, 0] + c[:, 2] / 2) * ancho, (c[:, 1] + c[:, 3] / 2) * alto], 1)
    esquinas[:, [0, 2]] = esquinas[:, [0, 2]].clip(0, ancho)
    esquinas[:, [1, 3]] = esquinas[:, [1, 3]].clip(0, alto)
    if ((esquinas[:, 2] <= esquinas[:, 0]) | (esquinas[:, 3] <= esquinas[:, 1])).any():
        raise ValueError("Hay cajas sin ancho o sin alto: torchvision no las acepta.")
    return esquinas.astype(np.float32)


def a_xywhn(esquinas, ancho: int, alto: int) -> np.ndarray:
    """Inversa de `a_esquinas`: x1, y1, x2, y2 en píxeles → xc, yc, w, h normalizadas."""
    e = np.asarray(esquinas, dtype=float).reshape(-1, 4)
    return np.stack([(e[:, 0] + e[:, 2]) / 2 / ancho, (e[:, 1] + e[:, 3]) / 2 / alto,
                     (e[:, 2] - e[:, 0]) / ancho, (e[:, 3] - e[:, 1]) / alto], 1)


def aumentar(imagen, esquinas, giros: int, voltear_h: bool, voltear_v: bool):
    """Gira la imagen `giros` × 90° (antihorario, como np.rot90) y la voltea; mueve las cajas igual.

    `imagen`: (alto, ancho, canales), cuadrada. `esquinas`: (n, 4) x1, y1, x2, y2 en píxeles.
    """
    imagen = np.asarray(imagen)
    lado = imagen.shape[0]
    if imagen.shape[1] != lado:
        raise ValueError("La aumentación por giros supone imágenes cuadradas.")
    e = np.asarray(esquinas, dtype=np.float32).reshape(-1, 4).copy()
    for _ in range(giros % 4):
        imagen = np.rot90(imagen)
        e = np.stack([e[:, 1], lado - e[:, 2], e[:, 3], lado - e[:, 0]], 1)
    if voltear_h:
        imagen = imagen[:, ::-1]
        e = np.stack([lado - e[:, 2], e[:, 1], lado - e[:, 0], e[:, 3]], 1)
    if voltear_v:
        imagen = imagen[::-1]
        e = np.stack([e[:, 0], lado - e[:, 3], e[:, 2], lado - e[:, 1]], 1)
    return np.ascontiguousarray(imagen), e.astype(np.float32)


def filas_salida(nombre: str, esquinas, puntajes, etiquetas, ancho: int, alto: int):
    """Puntaje de la imagen (máxima confianza, 0 sin cajas) y cajas como en `cajas_val.csv`.

    Recibe la salida de torchvision ya pasada a NumPy. Frena ante clases distintas de panel,
    puntajes fuera de [0, 1] o valores no finitos, en vez de tratarlos como negativos.
    """
    e = np.asarray(esquinas, dtype=float).reshape(-1, 4)
    p = np.asarray(puntajes, dtype=float).reshape(-1)
    etiquetas = np.asarray(etiquetas).reshape(-1)
    if (len(p) != len(e) or len(etiquetas) != len(e) or not np.isfinite(e).all()
            or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not (etiquetas == CLASE_PANEL).all()):
        raise ValueError(f"Salida inválida o con una clase distinta de panel en {nombre}")
    xywh = a_xywhn(e, ancho, alto)
    filas = [dict(archivo=nombre, clase=0, confianza=float(c), xc=float(b[0]), yc=float(b[1]),
                  w=float(b[2]), h=float(b[3])) for c, b in zip(p, xywh)]
    return (float(p.max()) if len(p) else 0.0), filas


def aptitud(metricas: dict) -> float:
    """Criterio para elegir el mejor checkpoint: el mismo que usa Ultralytics con los YOLO."""
    return 0.1 * metricas["map50"] + 0.9 * metricas["map50_95"]
