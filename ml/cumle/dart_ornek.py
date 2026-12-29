"""Dart çözücüsünün Python ile aynı sonucu verdiğini sınayan örnekleri üretir: app/test/cozucu_ornek.json

    python ml/cumle/dart_ornek.py <model adı>

Çözücü ya da kalıplar değişince yeniden çalıştırılır, ardından app klasöründe `flutter test`.
"""
import json
import sys

import numpy as np

import akis
import akis_uret
import cozucu
from esik import tahminci


def ham_yukseklik(v):
    """Kotlin'in Dart'a gönderdiği bilek yüksekliği (SignClassifier.wristHeights); el yoksa 9."""
    y = np.full(len(v), 9., np.float32)
    for var, bilek in akis.ELLER:
        y = np.where(v[:, var] > .5, np.minimum(y, v[:, bilek]), y)
    return y


def ornek(v, t, ek_kesim, tahmin):
    ayar = cozucu.EK_KESIMLI if ek_kesim else cozucu.SECILEN
    n, adaylar, sureler = cozucu.parcalar(v, t, ayar)
    P = tahmin(np.stack([akis.model_girdisi(v[a:b]) for _, _, a, b, _ in adaylar]))
    P = np.where(P < 5e-4, 0, np.round(P, 4))  # dosya küçük kalsın
    en_iyi, puan = cozucu.coz(n, adaylar, sureler, np.log(P + ayar["eps"]), ayar)
    return dict(
        ek=ek_kesim,
        y=[float(x) for x in ham_yukseklik(v)],
        t=[float(x) for x in t],
        dilim=n,
        parca=[[int(q) for q in aday[:4]] + [float(aday[4])] for aday in adaylar],
        p=[{str(i): float(satir[i]) for i in np.where(satir > 0)[0]} for satir in P],
        cumle=" ".join(map(str, cozucu.CUMLELER[en_iyi])),
        puan=puan,
    )


def main():
    kalipli, kalip_disi = akis_uret.akislar("val"), akis_uret.akislar("val", disi=True)
    secilen = [a for k in kalipli for a in kalipli[k][3::300]] + [a for k in kalip_disi for a in kalip_disi[k][5::450]]
    tahmin = tahminci(sys.argv[1])
    ornekler = [ornek(v, t, ek, tahmin) for ek in (False, True) for _, v, t in secilen]
    with open(akis.K / "app/test/cozucu_ornek.json", "w") as f:
        json.dump(ornekler, f)
    print(len(ornekler), "ornek")


if __name__ == "__main__":
    main()
