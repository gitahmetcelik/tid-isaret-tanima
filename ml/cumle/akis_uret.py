"""Ölçümlerde kullanılan benzetim akışları. Diğer betikler akislar() ile çağırır.

Kalıba uyan diziler "doğru cümle kuruluyor mu", kalıp dışı diziler "olmayan cümle uyduruluyor mu" sorusu içindir.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis

# ad: (işaretler arası süre, bozuk mu, akıcı mı)
KOSULLAR = {
    "hizli": ((0, .3), False, False),
    "normal": ((.3, 1.), False, False),
    "normal_bozuk": ((.3, 1.), True, False),
    "akici": ((.2, .45), False, True),
    "akici_bozuk": ((.2, .45), True, True),
}
PARCA_SAYISI = 4  # her koşul bu kadar iş parçasına bölünür; değişirse rastgele sayılar da değişir
TELEFON_FPS = (8., 14.)


def _uret(is_tanimi):
    kume, kosul, parca, tekrar, kalip_disi = is_tanimi
    d = akis.Veri(kume)
    kur = akis.kalip_disi_diziler if kalip_disi else akis.kalip_dizileri
    diziler = kur(d, np.random.default_rng(5), tekrar)[parca::PARCA_SAYISI]
    r = np.random.default_rng([parca, sum(map(ord, kosul))])
    ara_sn, bozuk, akici = KOSULLAR[kosul]
    sonuc = []
    for isaretler, klipler in diziler:
        v, t, _ = akis.akis_kur([d.klip(i) for i in klipler], r, ara_sn, TELEFON_FPS, bozuk, akici)
        sonuc.append((isaretler, v, t))
    return sonuc


def akislar(kume, tekrar=1, kosullar=KOSULLAR, disi=False):
    """{koşul: [(işaretler, kareler, zamanlar)]}"""
    isler = [(kume, kosul, parca, tekrar, disi) for kosul in kosullar for parca in range(PARCA_SAYISI)]
    with ProcessPoolExecutor(6) as p:
        parcalar = list(p.map(_uret, isler))
    return {kosul: sum(parcalar[PARCA_SAYISI * i:PARCA_SAYISI * (i + 1)], []) for i, kosul in enumerate(kosullar)}
