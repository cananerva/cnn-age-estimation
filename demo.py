"""
CNN ile Yuz Fotografindan Yas Tahmini - canli webcam demosu.

Calistirma:  python demo.py
Tuslar:      q = cikis, f = tam ekran ac/kapat

Goruntu kaydedilmez; her kare yalnizca anlik tahmin icin kullanilir.
"""
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
from tensorflow import keras

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_VAR = True
except ImportError:          # PIL yoksa yazilar OpenCV ile, Turkce karaktersiz cizilir
    PIL_VAR = False

# ---------------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------------
KLASOR = os.path.dirname(os.path.abspath(__file__))
MODEL = keras.models.load_model(os.path.join(KLASOR, "MobileNetV2.keras"))

PAY = 0.3               # yuz kutusunun etrafina eklenen kirpma payi
MAKS_YUZ = 2            # ayni anda takip edilen en fazla yuz
KAYIP_MAX = 10          # bu kadar kare gorulmeyen yuzun takibi birakilir
BANT_MIN = 190          # tahminin guvenilir oldugu yuz genisligi alt siniri (piksel)
BANT_MAX = 220          # ust sinir
GECMIS = 15             # ortalamasi alinan son kare sayisi
MIN_KARE = 5            # sayi gostermeden once beklenen kare sayisi
TEST_MAE = 6.36         # notebook'taki test MAE'si
AYNA = True             # goruntuyu ayna gibi goster (kullanici icin daha dogal)
DEBUG = False           # True yapilirsa her tahmin terminale yazdirilir

PENCERE = "Yas Tahmini"
GRUPLAR = [(12, "0-12"), (19, "13-19"), (35, "20-35"), (50, "36-50"), (65, "51-65"), (200, "65+")]

# Renkler (OpenCV BGR sirasiyla)
YESIL = (110, 200, 70)
TURUNCU = (40, 165, 255)
BEYAZ = (255, 255, 255)
GRI = (185, 185, 185)
KOYU = (25, 25, 25)


def yas_grubu(yas):
    for sinir, ad in GRUPLAR:
        if yas <= sinir:
            return ad
    return GRUPLAR[-1][1]


# ---------------------------------------------------------------------------
# Yazi cizimi: OpenCV Turkce karakter cizemedigi icin yazilar PIL ile ciziliyor
# ---------------------------------------------------------------------------
FONT_ADAYLARI = {
    False: ["/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    True: ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
           "/Library/Fonts/Arial Bold.ttf",
           "C:/Windows/Fonts/arialbd.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
}
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


class Yazici:
    """Bir karedeki tum yazilari biriktirip tek seferde cizer."""

    def __init__(self):
        self.fontlar = {}
        self.liste = []

    def _font(self, boyut, kalin):
        anahtar = (boyut, kalin)
        if anahtar not in self.fontlar:
            self.fontlar[anahtar] = None
            if PIL_VAR:
                for yol in FONT_ADAYLARI[kalin] + FONT_ADAYLARI[not kalin]:
                    if os.path.exists(yol):
                        try:
                            self.fontlar[anahtar] = ImageFont.truetype(yol, boyut)
                            break
                        except OSError:
                            pass
        return self.fontlar[anahtar]

    def olc(self, metin, boyut, kalin=False):
        font = self._font(boyut, kalin)
        if font is not None:
            x1, y1, x2, y2 = font.getbbox(metin)
            return x2, y2
        (g, y), _ = cv2.getTextSize(metin.translate(ASCII), cv2.FONT_HERSHEY_SIMPLEX,
                                    boyut / 30, 2 if kalin else 1)
        return g, y

    def ekle(self, metin, x, y, boyut, renk=BEYAZ, kalin=False):
        """(x, y) yazinin sol ust kosesi."""
        self.liste.append((metin, int(x), int(y), boyut, renk, kalin))

    def ciz(self, frame):
        if not self.liste:
            return frame
        if PIL_VAR and self._font(20, False) is not None:
            resim = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            kalem = ImageDraw.Draw(resim)
            for metin, x, y, boyut, renk, kalin in self.liste:
                kalem.text((x, y), metin, font=self._font(boyut, kalin), fill=renk[::-1])
            frame = cv2.cvtColor(np.array(resim), cv2.COLOR_RGB2BGR)
        else:
            for metin, x, y, boyut, renk, kalin in self.liste:
                olcek = boyut / 30
                _, yuk = self.olc(metin, boyut, kalin)
                cv2.putText(frame, metin.translate(ASCII), (x, y + yuk), cv2.FONT_HERSHEY_SIMPLEX,
                            olcek, renk, 2 if kalin else 1, cv2.LINE_AA)
        self.liste = []
        return frame


# ---------------------------------------------------------------------------
# Cizim yardimcilari
# ---------------------------------------------------------------------------
def yari_saydam(frame, x1, y1, x2, y2, renk, alfa=0.6):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    kaplama = np.full_like(roi, renk)
    cv2.addWeighted(kaplama, alfa, roi, 1 - alfa, 0, dst=roi)


def kose_cerceve(frame, x, y, w, h, renk, kalinlik=3):
    """Yuzun etrafina tam kutu yerine dort kose isareti cizer."""
    L = int(w * 0.22)
    for kx, ky, dx, dy in [(x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
        cv2.line(frame, (kx, ky), (kx + dx * L, ky), renk, kalinlik, cv2.LINE_AA)
        cv2.line(frame, (kx, ky), (kx, ky + dy * L), renk, kalinlik, cv2.LINE_AA)


def kart_konumu(frame, x, y, w, h, kart_g, kart_y, ust_bosluk):
    """Karti yuzun ustune koyar; yer yoksa altina."""
    kx = int(np.clip(x + w / 2 - kart_g / 2, 5, frame.shape[1] - kart_g - 5))
    ky = y - kart_y - 10
    if ky < ust_bosluk + 5:
        ky = y + h + 10
    ky = int(min(ky, frame.shape[0] - kart_y - 5))
    return kx, ky


def yas_karti(frame, yazici, x, y, w, h, gecmis, ust_bosluk):
    kart_g, kart_y = max(w, 190), 86
    kx, ky = kart_konumu(frame, x, y, w, h, kart_g, kart_y, ust_bosluk)
    yari_saydam(frame, kx, ky, kx + kart_g, ky + kart_y, KOYU, 0.72)
    cv2.rectangle(frame, (kx, ky), (kx + 4, ky + kart_y), YESIL, -1)    # sol kenarda renk serit

    if len(gecmis) < MIN_KARE:
        yazici.ekle("Ölçülüyor...", kx + 16, ky + 14, 24, BEYAZ, kalin=True)
        yazici.ekle("Kameraya düz bakın", kx + 16, ky + 48, 16, GRI)
    else:
        yas = float(np.mean(gecmis))
        sayi = f"{yas:.0f}"
        sg, _ = yazici.olc(sayi, 44, kalin=True)
        yazici.ekle(sayi, kx + 16, ky + 8, 44, BEYAZ, kalin=True)
        yazici.ekle("yaş", kx + 22 + sg, ky + 30, 18, GRI)
        yazici.ekle(f"Grup {yas_grubu(yas)}", kx + 16, ky + 58, 16, YESIL, kalin=True)

    # Altta kararlilik cubugu: ortalamaya giren kare sayisi
    oran = len(gecmis) / GECMIS
    cv2.rectangle(frame, (kx + 4, ky + kart_y - 4), (kx + kart_g, ky + kart_y), (70, 70, 70), -1)
    cv2.rectangle(frame, (kx + 4, ky + kart_y - 4), (kx + 4 + int((kart_g - 4) * oran), ky + kart_y),
                  YESIL, -1)


def mesafe_karti(frame, yazici, x, y, w, h, ust_bosluk):
    mesaj = "Biraz yaklaşın" if w < BANT_MIN else "Biraz uzaklaşın"
    kart_g, kart_y = max(w, 210), 70
    kx, ky = kart_konumu(frame, x, y, w, h, kart_g, kart_y, ust_bosluk)
    yari_saydam(frame, kx, ky, kx + kart_g, ky + kart_y, KOYU, 0.72)
    cv2.rectangle(frame, (kx, ky), (kx + 4, ky + kart_y), TURUNCU, -1)
    yazici.ekle(mesaj, kx + 16, ky + 10, 20, TURUNCU, kalin=True)

    # Mesafe gostergesi: yesil bolge uygun aralik, beyaz cizgi su anki yuz genisligi
    gmin, gmax = BANT_MIN - 90, BANT_MAX + 90
    bx1, bx2, by = kx + 16, kx + kart_g - 16, ky + 48
    olcek = lambda v: int(bx1 + (np.clip(v, gmin, gmax) - gmin) / (gmax - gmin) * (bx2 - bx1))
    cv2.rectangle(frame, (bx1, by), (bx2, by + 8), (80, 80, 80), -1)
    cv2.rectangle(frame, (olcek(BANT_MIN), by), (olcek(BANT_MAX), by + 8), YESIL, -1)
    cv2.rectangle(frame, (olcek(w) - 2, by - 4), (olcek(w) + 2, by + 12), BEYAZ, -1)


def ust_bant(frame, yazici, fps):
    G = frame.shape[1]
    yari_saydam(frame, 0, 0, G, 44, KOYU, 0.65)
    yazici.ekle("Yaş Tahmini", 14, 11, 22, BEYAZ, kalin=True)
    hata = f"{TEST_MAE:.1f}".replace(".", ",")
    sag = f"MobileNetV2  ·  ort. hata ±{hata} yaş  ·  {fps:.0f} FPS"
    sg, _ = yazici.olc(sag, 14)
    yazici.ekle(sag, G - sg - 14, 16, 14, GRI)
    return 44


def alt_bant(frame, yazici):
    G, Y = frame.shape[1], frame.shape[0]
    yari_saydam(frame, 0, Y - 30, G, Y, KOYU, 0.55)
    yazici.ekle("Görüntü kaydedilmez", 14, Y - 22, 13, GRI)
    sag = "q: çıkış   f: tam ekran"
    sg, _ = yazici.olc(sag, 13)
    yazici.ekle(sag, G - sg - 14, Y - 22, 13, GRI)


def bos_ekran(frame, yazici):
    G, Y = frame.shape[1], frame.shape[0]
    metin = "Kameraya düz bakın"
    mg, my = yazici.olc(metin, 24, kalin=True)
    yari_saydam(frame, G / 2 - mg / 2 - 24, Y / 2 - 30, G / 2 + mg / 2 + 24, Y / 2 + 30, KOYU, 0.6)
    yazici.ekle(metin, G / 2 - mg / 2, Y / 2 - my / 2 - 2, 24, BEYAZ, kalin=True)


# ---------------------------------------------------------------------------
# Yuz kirpma ve takip (Samira'nin demosundaki mantik)
# ---------------------------------------------------------------------------
def yuz_kirp(frame, x, y, w, h):
    pad_x = int(w * PAY)
    pad_y = int(h * PAY)
    # Yuz kadrajin kenarina yakinsa kirpma tasmasin diye kenarlara siyah pay ekleniyor;
    # boylece kirpik hep kare kaliyor ve 224x224'e getirilirken yuz basik/uzun gorunmuyor
    kenar = max(pad_x, pad_y)
    genis = cv2.copyMakeBorder(frame, kenar, kenar, kenar, kenar, cv2.BORDER_CONSTANT)
    x, y = x + kenar, y + kenar
    kirpik = genis[y - pad_y:y + h + pad_y, x - pad_x:x + w + pad_x]
    return cv2.resize(kirpik, (224, 224))


def en_yakin_takip(takipler, cx, cy, w, eslesen):
    en_iyi, en_mesafe = None, float("inf")
    for t in takipler:
        if id(t) in eslesen:
            continue
        m = np.hypot(t["cx"] - cx, t["cy"] - cy)
        if m < en_mesafe and m < max(w, 60):
            en_iyi, en_mesafe = t, m
    return en_iyi


def kamera_ac():
    # CAP_DSHOW sadece Windows'ta var; Mac/Linux'ta varsayilan arka uc kullaniliyor
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(0)
    # Bant sinirlari piksel cinsinden; farkli kamerada da ayni anlama gelsin diye
    # cozunurlugu sabitliyoruz
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit("Kamera açılamadı")
    print("Kamera çözünürlüğü:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
          int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    return cap


# ---------------------------------------------------------------------------
# Ana dongu
# ---------------------------------------------------------------------------
def main():
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = kamera_ac()
    cv2.namedWindow(PENCERE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PENCERE, 960, 720)

    yazici = Yazici()
    takipler = []           # her yuz icin: merkez, tahmin gecmisi, kayip sayaci
    fps, onceki = 0.0, time.perf_counter()

    hatali_kare = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            # Mac'te kamera acildiktan sonra ilk kareler bos gelebiliyor;
            # hemen kapatmak yerine bir sure tekrar deniyoruz
            hatali_kare += 1
            if hatali_kare > 50:
                print("Kameradan görüntü alınamadı. Kamera izni verildiyse Terminal'i "
                      "tamamen kapatıp (Cmd+Q) yeniden açın.")
                break
            time.sleep(0.05)
            continue
        hatali_kare = 0
        if AYNA:
            frame = cv2.flip(frame, 1)

        temiz = frame.copy()
        gri = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        yuzler = cascade.detectMultiScale(gri, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        yuzler = sorted(yuzler, key=lambda r: -r[2] * r[3])[:MAKS_YUZ]   # en buyuk yuzler

        ust_bosluk = ust_bant(frame, yazici, fps)
        eslesen = set()
        for (x, y, w, h) in yuzler:
            cx, cy = x + w / 2, y + h / 2
            takip = en_yakin_takip(takipler, cx, cy, w, eslesen)
            if takip is None:
                if len(takipler) >= MAKS_YUZ:
                    continue
                takip = {"cx": cx, "cy": cy, "gecmis": deque(maxlen=GECMIS), "kayip": 0}
                takipler.append(takip)
            takip["cx"], takip["cy"], takip["kayip"] = cx, cy, 0
            eslesen.add(id(takip))

            # Uygun mesafe disindaysa tahmin yapma, yonlendirme goster
            if not (BANT_MIN <= w <= BANT_MAX):
                takip["gecmis"].clear()
                kose_cerceve(frame, x, y, w, h, TURUNCU)
                mesafe_karti(frame, yazici, x, y, w, h, ust_bosluk)
                continue

            kirp = yuz_kirp(temiz, x, y, w, h)
            girdi = cv2.cvtColor(kirp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            # predict() her cagrida ek yuk getiriyor; tek resim icin dogrudan cagirmak daha hizli
            tahmin = float(MODEL(girdi[None], training=False)[0][0])
            takip["gecmis"].append(tahmin)
            if DEBUG:
                print(f"w={w} tahmin={tahmin:.1f} ortalama={np.mean(takip['gecmis']):.1f}")

            kose_cerceve(frame, x, y, w, h, YESIL)
            yas_karti(frame, yazici, x, y, w, h, takip["gecmis"], ust_bosluk)

        for t in takipler:
            if id(t) not in eslesen:
                t["kayip"] += 1
        takipler[:] = [t for t in takipler if t["kayip"] <= KAYIP_MAX]

        if len(yuzler) == 0:
            bos_ekran(frame, yazici)
        alt_bant(frame, yazici)
        frame = yazici.ciz(frame)

        simdi = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1 / max(simdi - onceki, 1e-6)) if fps else 1 / max(simdi - onceki, 1e-6)
        onceki = simdi

        cv2.imshow(PENCERE, frame)
        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        if tus == ord("f"):
            tam = cv2.getWindowProperty(PENCERE, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
            cv2.setWindowProperty(PENCERE, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_NORMAL if tam else cv2.WINDOW_FULLSCREEN)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
