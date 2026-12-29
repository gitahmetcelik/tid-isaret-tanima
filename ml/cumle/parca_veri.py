"""Eğitim için akış parçaları (30 FPS): data/onbellek/akis_train.npz ve akis_val.npz

    python ml/cumle/parca_veri.py

Olumlu örnek, art arda yapılan işaretlerden birinin gevşek sınırlarla kesilmişidir. Olumsuz örnek (226, "tek bir
işaret değil") birden çok işareti, bir işaretin yarısını ya da iki işaretin arasını kapsar.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis

RED = 226
EN_AZ_KARE = 8


def _birlestir(d, secilen, akici, r):
    """Klipleri geçişlerle uç uca ekler: (kareler, [(işaretin başı, sonu, kelime)]). Eli hiç kalkmayan klip varsa None."""
    parcalar, yerler, uzunluk, onceki = [], [], 0, None
    for sira, i in enumerate(secilen):
        klip = d.klip(i)
        ust = np.where(akis.el_yukarida(klip))[0]
        if len(ust) < 8:
            return None
        bas, son = ust[0], ust[-1] + 1
        if akici:  # iç uçlardaki dinlenme kesilir
            sol = max(bas - r.integers(0, 4), 0) if sira else 0
            sag = min(son + r.integers(0, 4), len(klip)) if sira + 1 < len(secilen) else len(klip)
            klip, bas, son = klip[sol:sag], bas - sol, son - sol
        if onceki is not None:
            n = int(akis.VIDEO_FPS * (r.uniform(.12, .5) if akici else r.uniform(0, .8)))
            parcalar.append(akis.gecis(onceki, klip[0], n, yumusak=not akici))
            uzunluk += n
        yerler.append((uzunluk + bas, uzunluk + son, int(d.y[i])))
        parcalar.append(klip)
        uzunluk += len(klip)
        onceki = klip[-1]
    return np.concatenate(parcalar), yerler


def _kesitler(yerler, r):
    """Kesilecek parçalar: (başlangıç, bitiş, etiket)."""
    for bas, son, kelime in yerler:
        yield bas - r.integers(-2, 13), son + r.integers(-2, 13), kelime
    for (a, b, _), (p, q, _) in zip(yerler, yerler[1:]):
        tur = r.random()
        ilk, ikinci = b - a, q - p
        if tur < .55:  # iki işaret birden
            yield a + r.uniform(-.2, .35) * ilk, q - r.uniform(-.2, .35) * ikinci, RED
        elif tur < .85:  # birinin sonu ile ötekinin başı
            yield a + r.uniform(.55, .9) * ilk, p + r.uniform(.1, .45) * ikinci, RED
        else:  # tek işaretin küçük bir ucu
            sure = r.uniform(.2, .45) * ilk
            bas = r.choice([a, b - sure])
            yield bas, bas + sure, RED


def _uret(is_tanimi):
    kume, no, adet = is_tanimi
    d = akis.Veri(kume)
    r = np.random.default_rng([7, no, len(kume)])
    kisiler = sorted(set(d.kisi))
    klipleri = {k: np.where(d.kisi == k)[0] for k in kisiler}
    X, Y = [], []
    while len(X) < adet:
        secilen = r.choice(klipleri[r.choice(kisiler)], r.choice([2, 3]))
        akis_ = _birlestir(d, secilen, r.random() < .5, r)
        if akis_ is None:
            continue
        v, yerler = akis_
        for bas, son, etiket in _kesitler(yerler, r):
            bas, son = max(int(bas), 0), min(int(son), len(v))
            if son - bas >= EN_AZ_KARE:
                X.append(v[bas:son].astype(np.float16))
                Y.append(etiket)
    return X, Y


def kaydet(ad, parcalar):
    """İş parçacıklarının (X, Y) çıktılarını data/onbellek/<ad>.npz olarak yazar."""
    X = sum((x for x, _ in parcalar), [])
    Y = np.array(sum((y for _, y in parcalar), []))
    np.savez(akis.K / f"data/onbellek/{ad}.npz", x=np.concatenate(X), boy=np.array([len(x) for x in X]), y=Y)
    print(ad, len(Y), "olumsuz", (Y == RED).sum(), "kare", sum(map(len, X)))


if __name__ == "__main__":
    for kume, adet in (("train", 6500), ("val", 1300)):
        with ProcessPoolExecutor(6) as p:
            kaydet(f"akis_{kume}", list(p.map(_uret, [(kume, no, adet) for no in range(6)])))
