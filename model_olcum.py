"""
Uc modelin demo laptopunda (CPU) boyut ve hiz olcumu.

Kullanim:
    python model_olcum.py
Model dosyalari (.keras) bu dosyayla ayni klasorde olmali.
Kaggle'daki TensorFlow/Keras surumuyle laptoptaki surum ayni olmali,
yoksa .keras dosyasi yuklenmeyebilir.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # GPU varsa bile kapat, demo CPU'da calisacak
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time
import numpy as np
import tensorflow as tf
from tensorflow import keras

MODELLER = ["MobileNetV2", "EfficientNetB0", "ResNet50"]
TEKRAR = 50

print("TensorFlow:", tf.__version__)
ornek = np.random.rand(1, 224, 224, 3).astype("float32")   # demodaki gibi 0-1 araliginda tek yuz

sonuclar = []
for ad in MODELLER:
    yol = f"{ad}.keras"
    if not os.path.exists(yol):
        print(f"{yol} bulunamadi, atlaniyor")
        continue

    model = keras.models.load_model(yol)
    boyut = os.path.getsize(yol) / 1e6
    parametre = model.count_params() / 1e6

    # Isinma: ilk cagrilar grafik kurulumunu icerir, olcume katilmaz
    for _ in range(5):
        model(ornek, training=False)

    # model.predict() her cagrida sabit bir maliyet ekledigi icin
    # tek resim olcumunde dogrudan model(...) cagriliyor
    sureler = []
    for _ in range(TEKRAR):
        t = time.perf_counter()
        model(ornek, training=False)
        sureler.append((time.perf_counter() - t) * 1000)

    ms = float(np.median(sureler))
    sonuclar.append((ad, boyut, parametre, ms, 1000 / ms))
    print(f"{ad}: tamam")

print()
print(f"{'Model':<16}{'Boyut (MB)':>12}{'Parametre (M)':>16}{'Tek tahmin (ms)':>18}{'FPS':>8}")
for ad, boyut, parametre, ms, fps in sonuclar:
    print(f"{ad:<16}{boyut:>12.1f}{parametre:>16.2f}{ms:>18.1f}{fps:>8.1f}")
