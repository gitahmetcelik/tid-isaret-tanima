"""Çözücü ayarını ve cümle kabul eşiğini doğrulama kümesinde karşılaştırır.

    python ml/cumle/esik.py tepe,tepe_ara <model adı> ...

Ayar adları cozucu.AYARLAR'dadır. Her hücre: doğru cümle / yanlış cümle / kalıp dışı kayıttan uydurulan cümle (%).
Uygulamadaki kabul eşiği (-2,8) bu ölçümle seçildi.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis_uret
import cozucu

ESIKLER = (-2, -2.5, -3, -3.5)


def tahminci(ad):
    """checkpoints/<ad>.pt için girdiler -> olasılıklar işlevi. torch yalnızca gerekince yüklenir."""
    import egitim
    model = egitim.yukle_model(ad)
    return lambda girdiler: egitim.tahmin_tam(model, girdiler)


def yuzde(kosul):
    return 100 * kosul.mean()


def main():
    baslangic = time.time()
    ayar_adlari, modeller = sys.argv[1].split(","), sys.argv[2:]
    kalipli = {k: v[::3] for k, v in akis_uret.akislar("val").items()}
    kalip_disi = {k: v[::2] for k, v in akis_uret.akislar("val", disi=True).items()}
    kumeler = [*kalipli.values(), *kalip_disi.values()]
    n = len(kalipli)
    for ayar_adi in ayar_adlari:
        ayar = cozucu.AYARLAR[ayar_adi]
        with ProcessPoolExecutor(6) as p:
            hazir = list(p.map(cozucu.hazirla, kumeler, [ayar] * len(kumeler)))
        parca_sayisi = np.mean([len(girdiler) / len(bilgi) for girdiler, bilgi in hazir])
        for ad in modeller:
            tahmin = tahminci(ad)
            sonuc = [cozucu.olc(a, bilgi, tahmin(girdiler), ayar) for a, (girdiler, bilgi) in zip(kumeler, hazir)]
            print("==", ad, ayar_adi, "esiksiz", [round(yuzde(dogru), 1) for dogru, _ in sonuc[:n]],
                  "parca", round(parca_sayisi, 1), f"{time.time() - baslangic:.0f}sn")
            for esik in ESIKLER:
                hucreler = []
                for kosul, (dogru, puan), (_, disi_puan) in zip(kalipli, sonuc[:n], sonuc[n:]):
                    kabul = puan >= esik
                    hucreler.append(f"{kosul} {yuzde(dogru & kabul):5.1f}/{yuzde(~dogru & kabul):4.1f}"
                                    f"/{yuzde(disi_puan >= esik):4.1f}")
                print(f"  puan>={esik:5}", " | ".join(hucreler), flush=True)
    print("(dogru/yanlis/kalip disinda uydurma)")


if __name__ == "__main__":
    main()
