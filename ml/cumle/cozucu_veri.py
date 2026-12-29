"""Eğitim için çözücünün kendi ürettiği parçalar: data/onbellek/akis2_train.npz ve akis2_val.npz

    python ml/cumle/cozucu_veri.py

Benzetim akışları çözücüye verilir ve her aday parça gerçek işaret sınırlarına göre etiketlenir: tek bir işareti
kapsıyorsa o kelime, değilse 226 ("tek bir işaret değil"). Böylece model, kullanımda göreceği parçaların aynısını görür.
Kare hızı yüksek tutulur; seyreltmeyi eğitimdeki artırma yapar.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis
import cozucu
from dayaniklilik import dinlenmesiz, dugmeye_uzanan
from parca_veri import EN_AZ_KARE, RED, kaydet

AYAR = {**cozucu.SECILEN, "pay": 7}
# (işaretler arası süre, akıcı mı); akıcı koşul iki kat sık seçilsin diye iki kez yazıldı
KOSULLAR = [((0, .3), False), ((.3, 1.), False), ((.12, .5), True), ((.12, .5), True)]


def _etiket(bas, son, sinirlar, kelimeler):
    """[bas, son] saniyeleri arasındaki parçanın etiketi; arada kalan belirsiz parçalar için None."""
    ortusme = [max(0, min(son, e) - max(bas, s)) / max(e - s, .1) for s, e in sinirlar]
    en_cok = int(np.argmax(ortusme))
    digeri = max((o for i, o in enumerate(ortusme) if i != en_cok), default=0)
    if ortusme[en_cok] >= .8 and digeri <= .2:
        return int(kelimeler[en_cok])
    if digeri >= .4 or ortusme[en_cok] <= .5:
        return RED
    return None


def _uret(is_tanimi):
    kume, no, adet = is_tanimi
    d = akis.Veri(kume)
    r = np.random.default_rng([11, no, len(kume)])
    kisiler = sorted(set(d.kisi))
    klipleri = {k: np.where(d.kisi == k)[0] for k in kisiler}
    X, Y = [], []
    while len(X) < adet:
        secilen = r.choice(klipleri[r.choice(kisiler)], r.choice([1, 2, 3, 4], p=[.1, .35, .35, .2]))
        ara_sn, akici = KOSULLAR[r.integers(4)]
        v, t, sinirlar = akis.akis_kur([d.klip(i) for i in secilen], r, ara_sn, (18., 30.), False, akici)
        bozma = r.random()
        if bozma < .3:
            v, t = dinlenmesiz(v, t)
        elif bozma < .45:
            v, t = dugmeye_uzanan(v, t, r)
        for _, _, bas, son, _ in cozucu.parcalar(v, t, AYAR)[1]:
            etiket = _etiket(t[bas], t[son - 1], sinirlar, d.y[secilen])
            if etiket is None or (etiket == RED and r.random() < .35):  # olumsuzlar çok baskın olmasın
                continue
            if son - bas >= EN_AZ_KARE:
                X.append(v[bas:son].astype(np.float16))
                Y.append(etiket)
    return X[:adet], Y[:adet]


if __name__ == "__main__":
    for kume, adet in (("train", 7000), ("val", 1100)):
        with ProcessPoolExecutor(6) as p:
            kaydet(f"akis2_{kume}", list(p.map(_uret, [(kume, no, adet) for no in range(6)])))
