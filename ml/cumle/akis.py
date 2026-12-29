"""Canlı kullanım benzetimi ve sürekli moddaki bölütleme.

Elimizde sürekli işaretleme videosu yok. Bu yüzden aynı kişinin AUTSL klipleri duraklamalarla uç uca eklenir ve
telefonun kare hızına indirilir. Sonrası uygulamadakiyle aynıdır: SegmentTracker.kt'nin durum makinesi, elin
göründüğü kısma kırpma ve 64 kareye örnekleme. Modele hiçbir işaret sınırı verilmez.

Bu dosya tek başına çalıştırılmaz; diğer betikler içe aktarır.

Bir kare 100 sayıdır (ml/features.py to_vec): 0-41 birinci el, 42-83 ikinci el, 84-97 gövde, 98-99 el görünüyor mu.
Koordinatlar omuz ortasına göre ve omuz genişliği cinsindendir; y aşağı doğru artar.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

K = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(K / "ml"))
import kaliplar

VIDEO_FPS = 30
# (el görünüyor mu sütunu, o elin bilek yüksekliği sütunu)
ELLER = ((98, 1), (99, 43))


def _cumleleri_yukle():
    """Doğrulanmış kalıplardan {işaret numaraları: Türkçe cümle}. Uygulama da varsayılan olarak bunları kullanır."""
    with open(K / "docs/SignList_ClassId_TR_EN.csv", encoding="utf-8-sig") as f:
        numara = {r["TR"]: int(r["ClassId"]) for r in csv.DictReader(f)}
    veri = json.loads((K / "ml/kaliplar.json").read_text(encoding="utf-8"))
    veri["kaliplar"] = [k for k in veri["kaliplar"] if not k.get("supheli")]
    return {tuple(numara[isaret] for isaret in dizi): cumle for dizi, cumle, _ in kaliplar.ac(veri)}


CUMLE = _cumleleri_yukle()
# İşaret sayısına göre gruplanmış diziler: {2: [[ben, hasta], ...], 3: ...}
UZUNLUGA_GORE = {n: np.array([d for d in CUMLE if len(d) == n]) for n in {len(d) for d in CUMLE}}


class Veri:
    """data/onbellek/<ad>.npz: değişken uzunluklu klipler art arda tek dizide durur."""

    def __init__(self, ad):
        d = dict(np.load(K / f"data/onbellek/{ad}.npz"))
        self.x = d["x"].astype(np.float32)
        self.boy = d["boy"]
        self.y = d["y"]
        self.bas = np.cumsum(self.boy) - self.boy
        self.kisi = np.array([a.split("_")[0] for a in d["ad"]])
        self.yer = {}  # (kişi, kelime) -> klip numaraları
        for i, (kisi, kelime) in enumerate(zip(self.kisi, self.y)):
            self.yer.setdefault((kisi, int(kelime)), []).append(i)

    def klip(self, i):
        return self.x[self.bas[i]:self.bas[i] + self.boy[i]]


def el_yukarida(kareler, sinir=1.0):
    """Kare başına: görünen ellerden en az biri, omuzların `sinir` omuz genişliği altından daha yukarıda mı?"""
    (var1, y1), (var2, y2) = ELLER
    return (((kareler[:, var1] > .5) & (kareler[:, y1] < sinir))
            | ((kareler[:, var2] > .5) & (kareler[:, y2] < sinir)))


def gizli_eli_sifirla(kareler):
    """Görünmeyen elin noktaları eğitim verisinde 0'dır."""
    kareler[:, :42] *= kareler[:, 98:99]
    kareler[:, 42:84] *= kareler[:, 99:]


def gecis(bas, son, n, yumusak=True, gurultu=None):
    """`bas` karesinden `son` karesine n karelik geçiş. Yumuşak geçişte el başta ve sonda kısa süre durur."""
    w = np.linspace(0, 1, n + 2)[1:-1, None]
    agirlik = np.clip((w - .3) / .4, 0, 1) if yumusak else w
    z = bas * (1 - agirlik) + son * agirlik
    z[:, 98:] = np.where(w < .5, bas[98:], son[98:])
    if gurultu is not None:
        z[:, :98] += gurultu
    gizli_eli_sifirla(z)
    return z.astype(np.float32)


def _ic_dinlenmeleri_kes(klipler):
    """Akıcı işaretleme: eller işaretler arasında dinlenmeye inmez. İlk kaydın başı ve son kaydın sonu kalır."""
    kesik = []
    for i, klip in enumerate(klipler):
        ust = np.where(el_yukarida(klip))[0]
        bas, son = (ust[0], ust[-1] + 1) if len(ust) > 5 else (0, len(klip))
        ilk_mi, son_mu = i == 0, i + 1 == len(klipler)
        kesik.append(klip[(0 if ilk_mi else bas):(len(klip) if son_mu else son)])
    return kesik


def _boz(v, r):
    """Kötü koşul: bazı karelerde el kaybolur, noktalar titrer, dikey ölçek değişir."""
    gorunen = v[:, 98:] * (r.random((len(v), 2)) > r.uniform(0, .3))
    v[:, :98] += r.normal(0, r.uniform(0, .04), (len(v), 98))
    v[:, 1:98:2] *= r.uniform(.75, 1.25)
    v[:, 98:] = gorunen
    gizli_eli_sifirla(v)


def akis_kur(klipler, r, ara_sn, fps, bozuk, akici=False):
    """Klipleri tek kayda çevirir: (kareler, zamanlar, gerçek işaret sınırları [(başlangıç, bitiş)], saniye).

    ara_sn: işaretler arası sürenin (en az, en çok) değeri. fps: tek değer ya da (en az, en çok).
    Zaman ekseni 30 FPS üretilir, sonra telefonun düzensiz kare hızına indirilir.
    r'den çekilen sayıların sırası değişirse benzetim kümeleri de değişir ve eski sonuçlarla karşılaştırılamaz.
    """
    def bekle(a, b, n):
        return gecis(a, b, n, gurultu=r.normal(0, .005, (n, 98)))

    if akici:
        klipler = _ic_dinlenmeleri_kes(klipler)
    parcalar = [bekle(klipler[0][0], klipler[0][0], 20)]
    sinirlar = []
    for i, klip in enumerate(klipler):
        son_mu = i + 1 == len(klipler)
        bas = sum(map(len, parcalar))
        ust = np.where(el_yukarida(klip))[0]
        sinirlar.append((bas + ust[0], bas + ust[-1]) if len(ust) else (bas, bas + len(klip)))
        parcalar.append(klip)
        sure = 1.5 if son_mu else r.uniform(*ara_sn)
        parcalar.append(bekle(klip[-1], klip[-1] if son_mu else klipler[i + 1][0], int(VIDEO_FPS * sure)))
    v = np.concatenate(parcalar)

    hiz = r.uniform(*fps) if isinstance(fps, tuple) else fps
    t = np.cumsum(r.uniform(.8, 1.2, int(len(v) / VIDEO_FPS * hiz * 1.3)) / hiz)
    t = t[t < (len(v) - 1) / VIDEO_FPS]
    v = v[(t * VIDEO_FPS).round().astype(int)].copy()
    if bozuk:
        _boz(v, r)
    return v, t, [(a / VIDEO_FPS, b / VIDEO_FPS) for a, b in sinirlar]


def bolumlere_ayir(v, t, on_kare=8, basla=2, bosluk=.6, en_uzun=6., en_az=12, sinir=1.0):
    """SegmentTracker.kt ile aynı durum makinesi: [(ilk kare, son kare + 1)].

    El `basla` kare üst üste yukarıda kalınca bölüm açılır ve önceki `on_kare` kare de eklenir. El `bosluk` saniye
    inik kalınca ya da `en_uzun` saniye dolunca kapanır; `en_az` kareden kısa bölümler atılır.
    """
    ust = el_yukarida(v, sinir)
    bolumler, onceki, ust_uste = [], [], 0
    acik = False
    for i in range(len(v)):
        if not acik:
            onceki = (onceki + [i])[-on_kare:] if on_kare else [i]
            ust_uste = ust_uste + 1 if ust[i] else 0
            if ust_uste >= basla:
                acik = True
                ilk = onceki[0]
                acilis = son_hareket = t[i]
        else:
            if ust[i]:
                son_hareket = t[i]
            if t[i] - son_hareket >= bosluk or t[i] - acilis >= en_uzun:
                if i + 1 - ilk >= en_az:
                    bolumler.append((ilk, i + 1))
                acik, onceki, ust_uste = False, [], 0
    return bolumler


def model_girdisi(v):
    """Elin göründüğü kısma kırpar (±1 kare) ve 64 kareye örnekler; Kotlin'deki kirp() + SignClassifier ile aynı."""
    gorunen = np.where((v[:, 98:] > .5).any(1))[0]
    if len(gorunen):
        kirpik = v[max(gorunen[0] - 1, 0):min(gorunen[-1] + 2, len(v))]
        if len(kirpik) >= 8:
            v = kirpik
    konum = np.linspace(0, len(v) - 1, 64)
    alt = np.floor(konum).astype(int)
    ust = np.minimum(alt + 1, len(v) - 1)
    w = (konum - alt)[:, None]
    z = v[alt] * (1 - w) + v[ust] * w
    z[:, 98:] = z[:, 98:] > .5
    return z.astype(np.float32)


def kaliba_uydur(P, esik=.10):
    """İşaret sınırları biliniyorken en olası kalıp (Dart: KalipMotoru.coz). Eşiği geçen yoksa None."""
    if len(P) not in UZUNLUGA_GORE:
        return None
    diziler = UZUNLUGA_GORE[len(P)]
    log_p = np.log(P + 1e-6)
    ortalama = sum(log_p[j, diziler[:, j]] for j in range(len(P))) / len(P)
    en_iyi = ortalama.argmax()
    return tuple(diziler[en_iyi]) if ortalama[en_iyi] >= np.log(esik) else None


def kalip_dizileri(d, r, tekrar):
    """Her kişi için, bütün kelimeleri o kişide bulunan her kalıp: [(işaretler, klip numaraları)]."""
    diziler = []
    for kisi in sorted(set(d.kisi)):
        for dizi in CUMLE:
            if all((kisi, kelime) in d.yer for kelime in dizi):
                diziler += [(dizi, [int(r.choice(d.yer[kisi, kelime])) for kelime in dizi]) for _ in range(tekrar)]
    return diziler


def kalip_disi_diziler(d, r, tekrar):
    """Hiçbir kalıba uymayan 1-3 işaretlik diziler; bunlardan cümle çıkması uydurmadır.

    Yarısı 226 kelimeden, yarısı yalnızca kalıplarda geçen kelimelerden seçilir (ikincisi daha zordur).
    """
    kalip_kelimeleri = {kelime for dizi in CUMLE for kelime in dizi}
    diziler = []
    for kisi in sorted(set(d.kisi)):
        hepsi = sorted({kelime for k, kelime in d.yer if k == kisi})
        kaliptakiler = [kelime for kelime in hepsi if kelime in kalip_kelimeleri]
        eklenen = 0
        while eklenen < 150 * tekrar:
            havuz = kaliptakiler if r.random() < .5 else hepsi
            dizi = tuple(int(q) for q in r.choice(havuz, r.choice([1, 2, 3], p=[.2, .5, .3])))
            if dizi not in CUMLE:
                diziler.append((dizi, [int(r.choice(d.yer[kisi, kelime])) for kelime in dizi]))
                eklenen += 1
    return diziler
