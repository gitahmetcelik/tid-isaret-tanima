"""Çözücü zor kayıtlarda ne kadar dayanıyor? Doğrulama kümesinin akışları bozulup yeniden ölçülür.

    python ml/cumle/dayaniklilik.py <model adı> ...

dinlenmesiz: kaydın başında ve sonunda eller inik beklemiyor. dugme: kayıt düğmesine uzanan el görünüyor.
yavas14 / hizli07: işaretler 1,4 kat yavaş / 0,7 kat sürede yapılıyor.
Her hücre: doğru cümle / yanlış cümle / uydurma (%).
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis
import akis_uret
import cozucu
from esik import tahminci, yuzde

ESIK = -2.5


def dinlenmesiz(v, t):
    """Baştaki ve sondaki inik el karelerini atar."""
    ust = np.where(akis.el_yukarida(v, 1.1))[0]
    if len(ust) < 3:
        return v, t
    bas, son = max(ust[0] - 2, 0), min(ust[-1] + 3, len(v))
    return v[bas:son], t[bas:son]


def dugmeye_uzanan(v, t, r):
    """İlk ve son 6 kareye, ekrandaki düğmeye uzanan bir el ekler."""
    v = v.copy()
    for aralik in (slice(0, 6), slice(len(v) - 6, len(v))):
        kareler = v[aralik]
        n = len(kareler)
        x = np.full((n, 21), .3)
        y = np.repeat(np.linspace(2.2, 1.6, n)[:, None], 21, 1)
        el = r.normal(0, .6, (1, 21, 2)) + np.stack([x, y], -1)
        kareler[:, 42:84] = el.reshape(n, 42)
        kareler[:, 99] = 1
    return v, t


BOZMALAR = {
    "asil": lambda v, t, r: (v, t),
    "dinlenmesiz": lambda v, t, r: dinlenmesiz(v, t),
    "dugme": dugmeye_uzanan,
    "yavas14": lambda v, t, r: (v, t * 1.4),
    "hizli07": lambda v, t, r: (v, t * .7),
}


def _hazirla(is_tanimi):
    bozma, akislar = is_tanimi
    r = np.random.default_rng(1)
    bozuk = [(isaretler, *BOZMALAR[bozma](v, t, r)) for isaretler, v, t in akislar]
    return bozuk, cozucu.hazirla(bozuk)


def main():
    kalipli, kalip_disi = akis_uret.akislar("val"), akis_uret.akislar("val", disi=True)
    satirlar = [(kosul, bozma) for kosul in ("normal", "akici_bozuk") for bozma in BOZMALAR]
    isler = []
    for kosul, bozma in satirlar:
        isler += [(bozma, kalipli[kosul][::4]), (bozma, kalip_disi[kosul][::3])]
    with ProcessPoolExecutor(6) as p:
        hazir = list(p.map(_hazirla, isler))
    for ad in sys.argv[1:]:
        tahmin = tahminci(ad)
        sonuc = [cozucu.olc(a, bilgi, tahmin(girdiler)) for a, (girdiler, bilgi) in hazir]
        print("==", ad, f"(dogru/yanlis/uydurma, puan>={ESIK})")
        for (kosul, bozma), (dogru, puan), (_, disi_puan) in zip(satirlar, sonuc[::2], sonuc[1::2]):
            kabul = puan >= ESIK
            print(f"  {kosul:12}{bozma:12} {yuzde(dogru & kabul):5.1f}/{yuzde(~dogru & kabul):4.1f}"
                  f"/{yuzde(disi_puan >= ESIK):4.1f}")


if __name__ == "__main__":
    main()
