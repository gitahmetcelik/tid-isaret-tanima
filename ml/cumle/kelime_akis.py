"""Sürekli kelime modunun ölçümü: bekleme süresine göre ayırma ile kalıpsız çözücü karşılaştırılır.

    python ml/cumle/kelime_akis.py <model adı> ...

Her hücre: işaret dizisi tamamen doğru (%) / kelime hata oranı (%).
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis
import akis_uret
import cozucu
from esik import tahminci


def kelime_dizisi(dilim_sayisi, adaylar, dilim_suresi, log_p, ayar):
    """Kalıp aramadan en tutarlı bölünmenin kelimeleri (Dart: AkisCozucu.serbest)."""
    en_iyi = [(0., [])]
    for j in range(1, dilim_sayisi + 1):
        onceki_puan, onceki_kelimeler = en_iyi[j - 1]
        secenekler = [(onceki_puan - ayar["atla"] * dilim_suresi[j - 1], onceki_kelimeler)]
        for q, (i, bitis, _, _, sure) in enumerate(adaylar):
            if bitis == j:
                puan = en_iyi[i][0] + log_p[q].max() - cozucu.sure_cezasi(sure, ayar)
                secenekler.append((puan, en_iyi[i][1] + [int(log_p[q].argmax())]))
        en_iyi.append(max(secenekler, key=lambda s: s[0]))
    return en_iyi[dilim_sayisi][1]


def duzenleme_uzakligi(a, b):
    """a'yı b'ye çevirmek için gereken ekleme, silme ve değiştirme sayısı."""
    satir = np.arange(len(b) + 1)
    for i, x in enumerate(a):
        yeni = [i + 1]
        for j, y in enumerate(b):
            yeni.append(min(yeni[-1] + 1, satir[j + 1] + 1, satir[j] + (x != y)))
        satir = yeni
    return satir[-1]


def _cozucuyle(P, bilgi, atla):
    ayar = {**cozucu.SECILEN, "atla": atla}
    return [kelime_dizisi(n, adaylar, sureler, np.log(P[bas:bas + len(adaylar)] + 1e-4), ayar)
            for n, adaylar, sureler, bas in bilgi]


def _beklemeyle(tahmin, akislar, **ayirma):
    girdiler = [[akis.model_girdisi(v[a:b]) for a, b in akis.bolumlere_ayir(v, t, **ayirma)] for _, v, t in akislar]
    en_olasi = tahmin(np.stack(sum(girdiler, []))).argmax(1)
    diziler, bas = [], 0
    for g in girdiler:
        diziler.append([int(k) for k in en_olasi[bas:bas + len(g)]])
        bas += len(g)
    return diziler


def main():
    akislar = akis_uret.akislar("val", disi=True)
    with ProcessPoolExecutor(5) as p:
        hazir = list(p.map(cozucu.hazirla, akislar.values()))
    for ad in sys.argv[1:]:
        tahmin = tahminci(ad)
        sonuc = {}
        for kosul, (girdiler, bilgi) in zip(akislar, hazir):
            P = tahmin(girdiler)
            yontemler = {
                "eski": _beklemeyle(tahmin, akislar[kosul]),
                "b.4": _beklemeyle(tahmin, akislar[kosul], bosluk=.4, en_az=8),
                "cozucu2": _cozucuyle(P, bilgi, 2.),
                "cozucu8": _cozucuyle(P, bilgi, 8.),
            }
            gercek = [list(isaretler) for isaretler, _, _ in akislar[kosul]]
            isaret_sayisi = sum(map(len, gercek))
            for yontem, diziler in yontemler.items():
                tam = 100 * np.mean([g == d for g, d in zip(gercek, diziler)])
                hata = 100 * sum(duzenleme_uzakligi(g, d) for g, d in zip(gercek, diziler)) / isaret_sayisi
                sonuc.setdefault(yontem, []).append(f"{kosul} {tam:5.1f}/{hata:5.1f}")
        print("==", ad, "(dizi tam dogru / kelime hata orani)")
        for yontem, hucreler in sonuc.items():
            print(f"  {yontem:8}", " | ".join(hucreler))


if __name__ == "__main__":
    main()
