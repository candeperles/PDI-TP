"""Controles de conversión de cajas y salidas de Faster R-CNN, sin PyTorch ni dataset."""
import itertools
import unittest

import numpy as np

from pdi_tp import faster_rcnn


def caja_de_mascara(imagen):
    filas, columnas = np.nonzero(imagen[..., 0])
    return [columnas.min(), filas.min(), columnas.max() + 1, filas.max() + 1]


class FasterRcnnTest(unittest.TestCase):
    def test_ida_y_vuelta_entre_formatos(self):
        yolo = np.array([[0.5, 0.5, 0.2, 0.1], [0.1, 0.9, 0.1, 0.2]])
        esquinas = faster_rcnn.a_esquinas(yolo, 256, 256)
        np.testing.assert_allclose(esquinas[0], [102.4, 115.2, 153.6, 140.8], rtol=1e-6)
        np.testing.assert_allclose(faster_rcnn.a_xywhn(esquinas, 256, 256), yolo, rtol=1e-6)

    def test_imagen_sin_cajas(self):
        self.assertEqual(faster_rcnn.a_esquinas(np.zeros((0, 4)), 256, 256).shape, (0, 4))

    def test_rechaza_cajas_sin_area(self):
        with self.assertRaises(ValueError):
            faster_rcnn.a_esquinas([[0.5, 0.5, 0.0, 0.1]], 256, 256)

    def test_las_cajas_siguen_a_la_imagen_en_cada_giro_y_volteo(self):
        imagen = np.zeros((32, 32, 3), dtype=np.uint8)
        imagen[4:10, 20:28] = 255  # x de 20 a 28, y de 4 a 10
        esquinas = np.array([[20, 4, 28, 10]], dtype=np.float32)
        for giros, h, v in itertools.product(range(4), (False, True), (False, True)):
            nueva, cajas = faster_rcnn.aumentar(imagen, esquinas, giros, h, v)
            np.testing.assert_allclose(cajas[0], caja_de_mascara(nueva), err_msg=str((giros, h, v)))

    def test_salida_vacia_es_puntaje_cero(self):
        puntaje, filas = faster_rcnn.filas_salida("a.png", np.zeros((0, 4)), [], [], 256, 256)
        self.assertEqual((puntaje, filas), (0.0, []))

    def test_salida_con_cajas(self):
        puntaje, filas = faster_rcnn.filas_salida(
            "a.png", [[0, 0, 128, 64], [10, 10, 20, 20]], [0.3, 0.9], [1, 1], 256, 256)
        self.assertEqual(puntaje, 0.9)
        self.assertEqual(filas[0]["clase"], 0)
        np.testing.assert_allclose([filas[0][k] for k in ("xc", "yc", "w", "h")], [0.25, 0.125, 0.5, 0.25])

    def test_salida_invalida_frena(self):
        for etiquetas, puntajes in (([2], [0.5]), ([1], [1.5]), ([1], [np.nan])):
            with self.assertRaises(ValueError):
                faster_rcnn.filas_salida("a.png", [[0, 0, 1, 1]], puntajes, etiquetas, 256, 256)

    def test_aptitud_como_ultralytics(self):
        self.assertAlmostEqual(faster_rcnn.aptitud(dict(map50=0.8, map50_95=0.5)), 0.53)


if __name__ == "__main__":
    unittest.main()
