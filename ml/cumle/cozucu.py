"""Cümle çözücü: birden çok işaret içeren bir kaydı işaretlere ayırır ve bilinen bir cümleye bağlar.

1. El yüksekliğinden olası kesim noktaları bulunur (kesimler).
2. Kesimler arasındaki her aday parça modele sorulur (parcalar).
3. Kalıplarla en tutarlı bölünme dinamik programlamayla seçilir (coz).

Uygulamadaki karşılığı app/lib/cozucu.dart. Burada bir şey değişirse orada da değişmeli; ikisinin aynı sonucu
verdiği app/test/cozucu_test.dart ile denetlenir (örnekleri dart_ornek.py üretir). Tek başına çalıştırılmaz.
"""
import numpy as np

import akis

CUMLELER = list(akis.CUMLE)
UZUNLUK = np.array([len(c) for c in CUMLELER])
EN_UZUN = UZUNLUK.max()
ISARET = np.array([list(c) + [0] * (EN_UZUN - len(c)) for c in CUMLELER])  # kısa cümleler 0 ile doldurulur
IMKANSIZ = -1e9
HAREKET_PAYI = .15  # el dinlenme yüksekliğinden bu kadar yukarıdaysa hareket var sayılır

TEMEL = dict(
    el_yok=1.6,             # el görünmüyorsa varsayılan bilek yüksekliği
    seviyeler=(.1, .2, .35, .5, .7),  # dinlenme yüksekliğinin bu kadar üstüne kadar inişler kesim adayıdır
    en_kisa=2,              # bir inişin en az kare sayısı
    yakin=.25,              # iki kesim arasındaki en az süre (sn)
    en_cok=7,               # en çok kesim sayısı
    pay=3,                  # parçanın iki ucuna eklenen kare
    sure_ort=np.log(1.15), sure_sapma=.45,  # işaret süresinin log-normal dağılımı
    sure_agirligi=1.,
    atla=8.,                # okunmadan geçilen her hareketli saniyenin cezası
    eps=1e-4,
)
# Denenen ayarlar; "tepe" val akışlarıyla seçildi (esik.py) ve uygulamada kullanılıyor.
AYARLAR = dict(
    temel=TEMEL,
    tepe={**TEMEL, "sure_agirligi": .25, "tepe": .05},
    tepe_ara={**TEMEL, "tepe": .05, "uzun": 1.5, "ara": .4},
)
SECILEN = AYARLAR["tepe"]
# İlk çözüm güvenilir değilse denenir: uzun ve kesintisiz bölümlere eşit aralıklı kesimler de eklenir.
EK_KESIMLI = {**SECILEN, "uzun": 1.5, "ara": .6}


def bilek_yuksekligi(v, el_yok):
    """Kare başına en yukarıdaki bileğin yüksekliği; tek karelik kayıplar komşulardan doldurulur."""
    y = np.full(len(v), el_yok, np.float32)
    for var, bilek in akis.ELLER:
        y = np.where(v[:, var] > .5, np.minimum(y, v[:, bilek]), y)
    y = np.minimum(y, el_yok)
    q = np.pad(y, 1, mode="edge")
    return np.minimum(np.minimum(q[:-2], q[1:-1]), q[2:])


def _inisler(y, dinlenme, ayar):
    """Elin iki hareket arasında dinlenmeye yaklaştığı aralıkların en alçak noktaları: [(yükseklik, kare)]."""
    adaylar = []
    for seviye in ayar["seviyeler"]:
        fark = np.diff(np.concatenate([[0], (y >= dinlenme - seviye).astype(int), [0]]))
        for i, j in zip(np.where(fark == 1)[0], np.where(fark == -1)[0]):
            kenarda = i == 0 or j == len(y)
            if kenarda or j - i < ayar["en_kisa"]:
                continue
            en_alcak = y[i:j].max()
            kareler = np.where(y[i:j] >= en_alcak - .03)[0]
            adaylar.append((float(en_alcak), i + int(kareler[len(kareler) // 2])))
    return adaylar


def _tepeler(y, en_az):
    """Elin iki yanına göre en az `en_az` kadar aşağı indiği yerel noktalar: [(yükseklik, kare)]."""
    adaylar = []
    for i in range(1, len(y) - 1):
        if not (y[i] >= y[i - 1] and y[i] > y[i + 1]):
            continue
        sol = sag = y[i]
        j = i - 1
        while j >= 0 and y[j] <= y[i]:
            sol = min(sol, y[j])
            j -= 1
        j = i + 1
        while j < len(y) and y[j] <= y[i]:
            sag = min(sag, y[j])
            j += 1
        if y[i] - max(sol, sag) >= en_az:
            adaylar.append((float(y[i]), i))
    return adaylar


def _esit_kesimler(hareket, t, sinirlar, ayar):
    """El hiç inmeden `uzun` saniyeden uzun süren bölümlere yaklaşık `ara` saniyede bir kesim."""
    ek = []
    for a, b in zip(sinirlar, sinirlar[1:]):
        q = np.where(hareket[a:b])[0]
        if len(q) < 2:
            continue
        ilk, son = a + int(q[0]), a + int(q[-1])
        sure = t[son] - t[ilk]
        if sure < ayar["uzun"]:
            continue
        adet = min(int(round(sure / ayar["ara"])), 6)
        ek += [int(np.searchsorted(t, t[ilk] + sure * z / adet)) for z in range(1, adet)]
    return ek


def kesimler(v, t, ayar=SECILEN):
    """(kare başına hareket var mı, kesim noktaları). Kaydın başı ve sonu da listededir."""
    y = bilek_yuksekligi(v, ayar["el_yok"])
    dinlenme = np.percentile(y, 85)
    hareket = y < dinlenme - HAREKET_PAYI
    adaylar = _inisler(y, dinlenme, ayar)
    if ayar.get("tepe"):
        adaylar += _tepeler(y, ayar["tepe"])
    secilen = []
    for _, kare in sorted(adaylar, reverse=True):  # el en çok nerede indiyse önce o
        if all(abs(t[kare] - t[k]) >= ayar["yakin"] for k in secilen):
            secilen.append(kare)
    secilen = secilen[:ayar["en_cok"]]
    if ayar.get("ara"):
        secilen = set(secilen) | set(_esit_kesimler(hareket, t, [0] + sorted(secilen) + [len(v)], ayar))
    return hareket, [0] + sorted(secilen) + [len(v)]


def parcalar(v, t, ayar=SECILEN):
    """(dilim sayısı, [(i, j, ilk kare, son kare + 1, hareket süresi)], dilim başına hareket süresi).

    Dilim, art arda iki kesimin arasıdır; aday parça i. dilimden j. dilime kadar (j hariç) uzanır.
    """
    hareket, k = kesimler(v, t, ayar)
    kare_suresi = np.median(np.diff(t))
    dilim_suresi = [hareket[a:b].sum() * kare_suresi for a, b in zip(k, k[1:])]
    adaylar = []
    for i in range(len(k) - 1):
        for j in range(i + 1, len(k)):
            q = np.where(hareket[k[i]:k[j]])[0]
            if len(q) < 2:
                continue
            ilk, son = k[i] + q[0], k[i] + q[-1] + 1
            sure = t[son - 1] - t[ilk] + kare_suresi
            if .2 <= sure <= 4.5:
                adaylar.append((i, j, max(k[i], ilk - ayar["pay"]), min(k[j], son + ayar["pay"]), sure))
    return len(k) - 1, adaylar, dilim_suresi


def sure_cezasi(sure, ayar):
    """Olağandan kısa ya da uzun süren işaretin puan kaybı."""
    return ayar["sure_agirligi"] * .5 * ((np.log(sure) - ayar["sure_ort"]) / ayar["sure_sapma"]) ** 2


def coz(dilim_sayisi, adaylar, dilim_suresi, log_p, ayar=SECILEN):
    """En tutarlı cümle: (CUMLELER'deki sırası, işaret başına puan). log_p: aday parça başına 226 log olasılık."""
    # puan[j, m, c]: ilk j dilim bitti ve c. cümlenin ilk m işareti okundu
    puan = np.full((dilim_sayisi + 1, EN_UZUN + 1, len(CUMLELER)), IMKANSIZ, np.float32)
    puan[0, 0] = 0
    biten = {}  # j. dilimde biten parçalar
    for q, (i, j, _, _, sure) in enumerate(adaylar):
        biten.setdefault(j, []).append((i, log_p[q] - sure_cezasi(sure, ayar)))
    for j in range(1, dilim_sayisi + 1):
        puan[j] = puan[j - 1] - ayar["atla"] * dilim_suresi[j - 1]
        for i, kelime_puani in biten.get(j, []):
            for m in range(EN_UZUN):
                yeni = np.where(m < UZUNLUK, puan[i, m] + kelime_puani[ISARET[:, m]], IMKANSIZ)
                puan[j, m + 1] = np.maximum(puan[j, m + 1], yeni)
    son = puan[dilim_sayisi, UZUNLUK, np.arange(len(CUMLELER))] / UZUNLUK
    en_iyi = int(son.argmax())
    return en_iyi, float(son[en_iyi])


def hazirla(akislar, ayar=SECILEN):
    """Bütün akışların aday parçaları: (model girdileri, akış başına (dilim sayısı, adaylar, süreler, ilk girdi))."""
    girdiler, bilgi = [], []
    for _, v, t in akislar:
        n, adaylar, sureler = parcalar(v, t, ayar)
        bilgi.append((n, adaylar, sureler, len(girdiler)))
        girdiler += [akis.model_girdisi(v[a:b]) for _, _, a, b, _ in adaylar]
    return np.stack(girdiler), bilgi


def olc(akislar, bilgi, P, ayar=SECILEN):
    """Akış başına (cümle doğru mu, puan). P: hazirla() girdilerinin olasılıkları."""
    log_p = np.log(P + ayar["eps"])
    dogru, puan = [], []
    for (isaretler, _, _), (n, adaylar, sureler, bas) in zip(akislar, bilgi):
        if not adaylar:
            dogru.append(False)
            puan.append(-99.)
            continue
        en_iyi, p = coz(n, adaylar, sureler, log_p[bas:bas + len(adaylar)], ayar)
        # Aynı cümle iki işaret dizisiyle kurulabilir (BEN ekli, eksiz), o yüzden metin karşılaştırılır
        dogru.append(akis.CUMLE[CUMLELER[en_iyi]] == akis.CUMLE.get(tuple(isaretler)))
        puan.append(p)
    return np.array(dogru), np.array(puan)
