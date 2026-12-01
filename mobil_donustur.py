"""
MobileNetV2.keras modelini iPhone/tarayici surumu icin TensorFlow.js bicimine cevirir.

Calistirma (yas ortaminda):  python mobil_donustur.py
Cikti:  docs/model/model.json, docs/model/weights.bin, docs/model/test.json

Ek paket gerektirmez; Keras ile modeli acip katmanlari ve agirliklari TensorFlow.js'in
"layers model" bicimine yazar. Modelin icindeki on isleme (0-1 -> -1..1) tarayicida
yapildigi icin donusturulen model dogrudan -1..1 araligindaki goruntuyu alir.
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from tensorflow import keras

KLASOR = os.path.dirname(os.path.abspath(__file__))
CIKTI = os.path.join(KLASOR, "docs", "model")
GIRIS = "giris"


def gecmisler(obj):
    """Keras config'indeki inbound_nodes yapisindan kaynak katman adlarini toplar."""
    sonuc = []
    if isinstance(obj, dict):
        cfg = obj.get("config")
        if obj.get("class_name") == "__keras_tensor__" and isinstance(cfg, dict) and "keras_history" in cfg:
            sonuc.append(cfg["keras_history"][0])
        else:
            for v in obj.values():
                sonuc += gecmisler(v)
    elif isinstance(obj, (list, tuple)):
        # Keras 2 bicimi: ["katman_adi", 0, 0, {}]
        if len(obj) >= 3 and isinstance(obj[0], str) and isinstance(obj[1], int):
            sonuc.append(obj[0])
        else:
            for v in obj:
                sonuc += gecmisler(v)
    return sonuc


def aktivasyon(a):
    if isinstance(a, dict):
        a = a.get("config", {}).get("name") or a.get("class_name", "linear")
    return str(a).lower()


def katman_config(sinif, c, ad):
    """Keras 3 katman ayarlarini TensorFlow.js'in anladigi sade bicime cevirir."""
    if sinif == "Conv2D":
        return dict(name=ad, filters=c["filters"], kernel_size=list(c["kernel_size"]),
                    strides=list(c["strides"]), padding=c["padding"], data_format="channels_last",
                    dilation_rate=list(c.get("dilation_rate", [1, 1])),
                    activation=aktivasyon(c.get("activation", "linear")), use_bias=c["use_bias"])
    if sinif == "DepthwiseConv2D":
        return dict(name=ad, kernel_size=list(c["kernel_size"]), strides=list(c["strides"]),
                    padding=c["padding"], depth_multiplier=c.get("depth_multiplier", 1),
                    data_format="channels_last", dilation_rate=list(c.get("dilation_rate", [1, 1])),
                    activation=aktivasyon(c.get("activation", "linear")), use_bias=c["use_bias"])
    if sinif == "BatchNormalization":
        return dict(name=ad, axis=-1, momentum=c.get("momentum", 0.99), epsilon=c["epsilon"],
                    center=c.get("center", True), scale=c.get("scale", True))
    if sinif == "ReLU":
        conf = dict(name=ad)
        if c.get("max_value") is not None:
            conf["max_value"] = float(c["max_value"])
        return conf
    if sinif == "ZeroPadding2D":
        return dict(name=ad, padding=[list(p) for p in c["padding"]], data_format="channels_last")
    if sinif == "Add":
        return dict(name=ad)
    if sinif == "GlobalAveragePooling2D":
        return dict(name=ad, data_format="channels_last")
    if sinif == "Dense":
        return dict(name=ad, units=c["units"], activation=aktivasyon(c.get("activation", "linear")),
                    use_bias=c["use_bias"])
    if sinif == "Dropout":
        return dict(name=ad, rate=c["rate"])
    raise ValueError(f"Desteklenmeyen katman: {sinif} ({ad})")


def agirlik_adi(katman, degisken):
    ad = degisken.name.split("/")[-1].split(":")[0]
    if type(katman).__name__ == "DepthwiseConv2D" and ad == "kernel":
        ad = "depthwise_kernel"                 # TensorFlow.js'teki adi
    return f"{katman.name}/{ad}"


def test_girdisi():
    """Python ve tarayicida birebir ayni uretilen sabit test goruntusu (0-1 araliginda)."""
    i, j, c = np.meshgrid(np.arange(224), np.arange(224), np.arange(3), indexing="ij")
    return (0.5 + 0.5 * np.sin(0.05 * i + 0.07 * j + 1.3 * c)).astype(np.float32)[None]


def main():
    model = keras.models.load_model(os.path.join(KLASOR, "MobileNetV2.keras"))
    omurga = [l for l in model.layers if isinstance(l, keras.Model)][0]
    ust = model.layers[model.layers.index(omurga) + 1:]

    katmanlar = [{"class_name": "InputLayer", "name": GIRIS, "inbound_nodes": [],
                  "config": {"batch_input_shape": [None, 224, 224, 3], "dtype": "float32",
                             "sparse": False, "name": GIRIS}}]
    nesneler = []
    omurga_giris = omurga.layers[0].name

    for kc in omurga.get_config()["layers"]:
        sinif, ad = kc["class_name"], kc.get("name") or kc["config"]["name"]
        if sinif == "InputLayer":
            continue
        kaynaklar = [GIRIS if k == omurga_giris else k for k in gecmisler(kc["inbound_nodes"])]
        katmanlar.append({"class_name": sinif, "name": ad,
                          "config": katman_config(sinif, kc["config"], ad),
                          "inbound_nodes": [[[k, 0, 0, {}] for k in kaynaklar]]})
        nesneler.append(omurga.get_layer(ad))

    onceki = omurga.layers[-1].name
    for l in ust:
        sinif = type(l).__name__
        katmanlar.append({"class_name": sinif, "name": l.name,
                          "config": katman_config(sinif, l.get_config(), l.name),
                          "inbound_nodes": [[[onceki, 0, 0, {}]]]})
        nesneler.append(l)
        onceki = l.name

    # Agirliklar
    manifest, parcalar = [], []
    for l in nesneler:
        for v in l.weights:
            dizi = np.asarray(keras.ops.convert_to_numpy(v), dtype=np.float32)
            manifest.append({"name": agirlik_adi(l, v), "shape": list(dizi.shape), "dtype": "float32"})
            parcalar.append(dizi.tobytes())

    os.makedirs(CIKTI, exist_ok=True)
    with open(os.path.join(CIKTI, "weights.bin"), "wb") as f:
        for p in parcalar:
            f.write(p)
    model_json = {
        "format": "layers-model",
        "generatedBy": f"keras {keras.__version__}",
        "convertedBy": "mobil_donustur.py",
        "modelTopology": {
            "class_name": "Model", "keras_version": "2.15.0", "backend": "tensorflow",
            "config": {"name": "yas_mobil", "layers": katmanlar,
                       "input_layers": [[GIRIS, 0, 0]], "output_layers": [[onceki, 0, 0]]},
        },
        "weightsManifest": [{"paths": ["weights.bin"], "weights": manifest}],
    }
    with open(os.path.join(CIKTI, "model.json"), "w") as f:
        json.dump(model_json, f)

    # Test: tarayicidaki modelin ayni sonucu verdigini kontrol etmek icin
    beklenen = float(model(test_girdisi(), training=False)[0][0])
    with open(os.path.join(CIKTI, "test.json"), "w") as f:
        json.dump({"beklenen": beklenen}, f)

    boyut = sum(len(p) for p in parcalar) / 1e6
    print(f"{len(katmanlar)} katman, {len(manifest)} ağırlık, {boyut:.1f} MB")
    print(f"Test girdisi için beklenen tahmin: {beklenen:.3f}")
    print("Kaydedildi:", CIKTI)


if __name__ == "__main__":
    main()
