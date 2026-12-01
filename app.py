"""
CNN ile Yuz Fotografindan Yas Tahmini - arayuzlu demo.

Calistirma:  python app.py   (ya da klasordeki "Yas Tahmini" uygulamasina cift tiklayin)
Chrome varsa ayri bir uygulama penceresinde, yoksa varsayilan tarayicida acilir
(adres: http://127.0.0.1:5050). Pencere kapaninca program da kapanir.

Kamera goruntusu tarayicida alinir, yuz bulma ve yas tahmini bu bilgisayarda
Python ile yapilir. Hicbir goruntu kaydedilmez ve internete gonderilmez.
"""
import glob
import os
import subprocess
import threading
import time
import webbrowser
from collections import deque

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

# ---------------------------------------------------------------------------
# Ayarlar (demo.py ile ayni)
# ---------------------------------------------------------------------------
KLASOR = os.path.dirname(os.path.abspath(__file__))
PORT = 5050             # macOS'ta 5000 portunu AirPlay kullaniyor

PAY = 0.3               # yuz kutusunun etrafina eklenen kirpma payi
MAKS_YUZ = 2            # ayni anda takip edilen en fazla yuz
KAYIP_MAX = 10          # bu kadar kare gorulmeyen yuzun takibi birakilir
BANT_MIN = 190          # tahminin guvenilir oldugu yuz genisligi alt siniri (piksel)
BANT_MAX = 220          # ust sinir
GECMIS = 15             # ortalamasi alinan son kare sayisi
MIN_KARE = 5            # sayi gostermeden once beklenen kare sayisi

GRUPLAR = [(12, "0-12"), (19, "13-19"), (35, "20-35"), (50, "36-50"), (65, "51-65"), (200, "65+")]

# Notebook'taki test sonuclari (Bolum 5). None olanlar arayuzde "-" gorunur;
# notebook'taki gruba gore MAE ciktisindan doldurulabilir.
MODEL_BILGI = {
    "ad": "MobileNetV2",
    "test_mae": 6.36,
    "referans_mae": 14.97,
    "veri": "UTKFace, 23.704 yüz",
    "grup_mae": {"0-12": 4.21, "13-19": None, "20-35": 4.54,
                 "36-50": None, "51-65": 10.24, "65+": 12.48},
    "bant": [BANT_MIN, BANT_MAX],
}

# ---------------------------------------------------------------------------
# Model ve yuz bulucu
# ---------------------------------------------------------------------------
# TensorFlow'u yuklemek 10-20 saniye surdugu icin model arka planda yukleniyor;
# bu sirada pencere acilip "Model yukleniyor" ekrani gosteriliyor.
MODEL = None
MODEL_HATA = None
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def model_yukle():
    global MODEL, MODEL_HATA
    try:
        print("Model yükleniyor...")
        from tensorflow import keras
        model = keras.models.load_model(os.path.join(KLASOR, "MobileNetV2.keras"))
        model(np.zeros((1, 224, 224, 3), np.float32), training=False)     # isinma
        MODEL = model
        print("Model hazır.")
    except Exception as e:                      # hata arayuzde de gorunsun
        MODEL_HATA = str(e)
        print("Model yüklenemedi:", e)

kilit = threading.Lock()
takipler = []           # her yuz icin: id, merkez, tahmin gecmisi, kayip sayaci
sonraki_id = [1]


def yas_grubu(yas):
    for sinir, ad in GRUPLAR:
        if yas <= sinir:
            return ad
    return GRUPLAR[-1][1]


def yuz_kirp(frame, x, y, w, h):
    pad_x = int(w * PAY)
    pad_y = int(h * PAY)
    # Kenara yakin yuzde kirpik tasmasin ve kare kalsin diye kenarlara siyah pay ekleniyor
    kenar = max(pad_x, pad_y)
    genis = cv2.copyMakeBorder(frame, kenar, kenar, kenar, kenar, cv2.BORDER_CONSTANT)
    x, y = x + kenar, y + kenar
    kirpik = genis[y - pad_y:y + h + pad_y, x - pad_x:x + w + pad_x]
    return cv2.resize(kirpik, (224, 224))


def en_yakin_takip(cx, cy, w, eslesen):
    en_iyi, en_mesafe = None, float("inf")
    for t in takipler:
        if t["id"] in eslesen:
            continue
        m = np.hypot(t["cx"] - cx, t["cy"] - cy)
        if m < en_mesafe and m < max(w, 60):
            en_iyi, en_mesafe = t, m
    return en_iyi


def isle(frame):
    """Bir kareyi isler; bulunan yuzleri ve tahminleri dondurur."""
    gri = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    yuzler = CASCADE.detectMultiScale(gri, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    yuzler = sorted(yuzler, key=lambda r: -r[2] * r[3])[:MAKS_YUZ]     # en buyuk yuzler

    sonuc = []
    eslesen = set()
    for (x, y, w, h) in yuzler:
        x, y, w, h = int(x), int(y), int(w), int(h)
        cx, cy = x + w / 2, y + h / 2
        takip = en_yakin_takip(cx, cy, w, eslesen)
        if takip is None:
            if len(takipler) >= MAKS_YUZ:
                continue
            takip = {"id": sonraki_id[0], "cx": cx, "cy": cy,
                     "gecmis": deque(maxlen=GECMIS), "kayip": 0}
            sonraki_id[0] += 1
            takipler.append(takip)
        takip["cx"], takip["cy"], takip["kayip"] = cx, cy, 0
        eslesen.add(takip["id"])

        yuz = {"id": takip["id"], "x": x, "y": y, "w": w, "h": h}

        # Uygun mesafe disindaysa tahmin yapma, yonlendirme don
        if not (BANT_MIN <= w <= BANT_MAX):
            takip["gecmis"].clear()
            yuz.update(durum="yakin" if w < BANT_MIN else "uzak", yas=None, grup=None, ilerleme=0)
            sonuc.append(yuz)
            continue

        kirp = yuz_kirp(frame, x, y, w, h)
        girdi = cv2.cvtColor(kirp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tahmin = float(MODEL(girdi[None], training=False)[0][0])
        takip["gecmis"].append(tahmin)

        ilerleme = len(takip["gecmis"]) / GECMIS
        if len(takip["gecmis"]) < MIN_KARE:
            yuz.update(durum="olcum", yas=None, grup=None, ilerleme=ilerleme)
        else:
            yas = float(np.mean(takip["gecmis"]))
            yuz.update(durum="hazir", yas=round(yas, 1), grup=yas_grubu(yas), ilerleme=ilerleme)
        sonuc.append(yuz)

    for t in takipler:
        if t["id"] not in eslesen:
            t["kayip"] += 1
    takipler[:] = [t for t in takipler if t["kayip"] <= KAYIP_MAX]
    return sonuc


# ---------------------------------------------------------------------------
# Web sunucusu (yalnizca bu bilgisayardan erisilebilir)
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder=os.path.join(KLASOR, "web"), static_url_path="")


@app.get("/")
def anasayfa():
    return send_from_directory(app.static_folder, "index.html")


# Telefon surumunu (docs klasoru) bilgisayarda denemek icin: http://127.0.0.1:5050/mobil/
@app.get("/mobil/")
@app.get("/mobil/<path:yol>")
def mobil(yol="index.html"):
    return send_from_directory(os.path.join(KLASOR, "docs"), yol)


@app.get("/bilgi")
def bilgi():
    return jsonify({**MODEL_BILGI, "hazir": MODEL is not None, "hata": MODEL_HATA})


@app.post("/tahmin")
def tahmin():
    if MODEL is None:
        return jsonify({"hata": "Model henüz hazır değil", "yuzler": [], "sure_ms": 0}), 503
    veri = np.frombuffer(request.get_data(), np.uint8)
    frame = cv2.imdecode(veri, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"hata": "Görüntü okunamadı"}), 400
    t0 = time.perf_counter()
    with kilit:
        yuzler = isle(frame)
    return jsonify({"yuzler": yuzler, "sure_ms": round((time.perf_counter() - t0) * 1000, 1)})


# Pencere kapaninca programin da kapanmasi: sayfa duzenli olarak /nabiz gonderir,
# kapanirken /kapat gonderir. Birkac saniye icinde yeni nabiz gelmezse (yenileme degilse) cikilir.
son_nabiz = [time.time()]
kapat_istegi = [None]


@app.post("/nabiz")
def nabiz():
    son_nabiz[0] = time.time()
    return jsonify({"tamam": True})


@app.post("/kapat")
def kapat():
    kapat_istegi[0] = time.time()
    return jsonify({"tamam": True})


@app.post("/pencere")
def pencere():
    threading.Thread(target=pencere_ac, args=(f"http://127.0.0.1:{PORT}",), daemon=True).start()
    return jsonify({"tamam": True})


def kapanis_bekcisi():
    while True:
        time.sleep(1)
        istek = kapat_istegi[0]
        if istek and son_nabiz[0] < istek and time.time() - istek > 4:
            print("Pencere kapandı, program kapatılıyor.", flush=True)
            os._exit(0)


@app.post("/sifirla")
def sifirla():
    with kilit:
        takipler.clear()
        sonraki_id[0] = 1           # kisi numaralari yeniden 1'den baslasin
    return jsonify({"tamam": True})


# ---------------------------------------------------------------------------
# Uygulama penceresi
# ---------------------------------------------------------------------------
def chrome_bul():
    adaylar = sorted(glob.glob("/Applications/Google Chrome*.app/Contents/MacOS/Google Chrome"))
    adaylar += [os.path.expanduser("~/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                "/usr/bin/google-chrome"]
    return next((a for a in adaylar if os.path.exists(a)), None)


def pencere_ac(adres):
    """Chrome varsa adres cubugu olmayan ayri bir pencere acar, yoksa varsayilan tarayiciyi kullanir."""
    chrome = chrome_bul()
    if chrome is None:
        webbrowser.open(adres)
        return
    profil = os.path.join(os.path.expanduser("~"), ".yas-tahmini-chrome")   # uygulamaya ozel ayri profil
    komut = [chrome, f"--app={adres}", f"--user-data-dir={profil}", "--window-size=1440,900",
             "--no-first-run", "--no-default-browser-check",
             "--use-fake-ui-for-media-stream"]     # bu profilde kamera izni sorusunu otomatik onaylar
    subprocess.Popen(komut, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    adres = f"http://127.0.0.1:{PORT}"
    print(f"Arayüz: {adres}  (kapatmak için pencereyi kapatın ya da burada Ctrl+C)")
    threading.Thread(target=model_yukle, daemon=True).start()
    threading.Thread(target=kapanis_bekcisi, daemon=True).start()
    threading.Timer(0.5, lambda: pencere_ac(adres)).start()
    app.run(host="127.0.0.1", port=PORT, threaded=True)
