"""Son test: AUTSL test kümesi, eğitimde olmayan 6 kişi. Ayarlar önceden val ile seçildi, burada hiçbir şey seçilmez.

    python ml/cumle/son_test.py hazirla            test girdileri ve benzetim cümleleri (bir kez)
    python ml/cumle/son_test.py torch <ad> ...     checkpoints/<ad>.pt tahminleri
    python ml/cumle/son_test.py tahmin <ad>=<yol>  .tflite tahminleri (TensorFlow ortamı)
    python ml/cumle/son_test.py olc test -2.8 <ad> ...   SONUC.md + SONUC.json

Ara dosyalar cikti/ altındadır. Girdi adları <yöntem>_<küme>_<koşul> biçimindedir; yöntemler:
    eski    0,6 sn beklemeyle ayırma (önceki uygulama)
    coz     cümle çözücü            ek      eşit aralıklı ek kesimlerle çözücü
    kelime  önce bölütleme, sonra kalıpsız çözücü (sürekli kelime modu)
Küme V kalıba uyan, D kalıp dışı dizilerdir.
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

K = Path(__file__).resolve().parents[2]
CIKTI = K / "cikti"
KELIME_ESIGI = .6
GIRDI_OLMAYAN = ("y", "ad")  # son_girdi.npz'de model girdisi olmayan diziler

TEK_KELIME_BASLIK = dict(sabit="doğruluk", ayna="ayna görüntü", karma="zor koşul",
                         bilinmeyeni_kelime_sanma="bilmediğini kelime sanma")
CUMLE_BASLIK = dict(yeni_cumle="doğru", yeni_yanlis="yanlış cümle", yeni_uydurma="kalıp dışından cümle uydurma",
                    yeni_kelime="kelime dizisi doğru")


def girdileri_oku():
    d = dict(np.load(CIKTI / "son_girdi.npz"))
    return {ad: x for ad, x in d.items() if ad not in GIRDI_OLMAYAN}


def tahmin_yaz(ad, P):
    with open(CIKTI / f"son_P_{ad}.pkl", "wb") as f:
        pickle.dump(P, f)


def tflite_tahmin(tanimlar):
    import tensorflow as tf

    def calistir(model, girdiler):
        yorumlayici = tf.lite.Interpreter(model_content=model, num_threads=1)
        yorumlayici.allocate_tensors()
        giris = yorumlayici.get_input_details()[0]["index"]
        cikis = yorumlayici.get_output_details()[0]["index"]
        logitler = []
        for x in girdiler:
            yorumlayici.set_tensor(giris, x[None])
            yorumlayici.invoke()
            logitler.append(yorumlayici.get_tensor(cikis)[0].copy())
        return np.array(logitler, float)

    girdi_kumeleri = girdileri_oku()
    for tanim in tanimlar:
        ad, yol = tanim.split("=", 1)
        model = Path(yol).read_bytes()
        P = {}
        for kume, girdiler in girdi_kumeleri.items():
            dilimler = [d for d in np.array_split(girdiler, 24) if len(d)]
            with ThreadPoolExecutor(6) as p:
                z = np.concatenate(list(p.map(lambda d: calistir(model, d), dilimler)))
            z = np.exp(z - z.max(1, keepdims=True))
            P[kume] = (z / z.sum(1, keepdims=True))[:, :226]
        tahmin_yaz(ad, P)
        print(ad, {kume: p.shape for kume, p in P.items()}, flush=True)


def torch_tahmin(adlar):
    import egitim
    girdi_kumeleri = girdileri_oku()
    for ad in adlar:
        model = egitim.yukle_model(ad)
        tahmin_yaz(ad, {kume: egitim.tahmin_tam(model, x).astype(float) for kume, x in girdi_kumeleri.items()})
        print("tahmin bitti:", ad, flush=True)


def _hazirla(is_tanimi):
    """Bir yöntemin model girdileri ve sonucu yeniden birleştirmek için gereken bilgi."""
    import akis
    import cozucu
    yontem, akislar = is_tanimi
    if yontem == "coz":
        return cozucu.hazirla(akislar, cozucu.SECILEN)
    if yontem == "ek":
        return cozucu.hazirla(akislar, cozucu.EK_KESIMLI)
    girdiler, bilgi = [], []
    for _, v, t in akislar:
        bolumler = []
        for bas, son in akis.bolumlere_ayir(v, t, en_az=12 if yontem == "eski" else 8):
            v2, t2 = v[bas:son], t[bas:son]
            if yontem == "eski":
                bolumler.append(len(girdiler))
                girdiler.append(akis.model_girdisi(v2))
            else:
                n, adaylar, sureler = cozucu.parcalar(v2, t2)
                bolumler.append((n, adaylar, sureler, len(girdiler)))
                girdiler += [akis.model_girdisi(v2[a:b]) for _, _, a, b, _ in adaylar]
        bilgi.append(bolumler)
    return np.stack(girdiler), bilgi


def hazirla(kume):
    import akis_uret
    kalipli, kalip_disi = akis_uret.akislar(kume), akis_uret.akislar(kume, disi=True)
    akislar = {"V": kalipli, "D": kalip_disi}
    yontemler = [("eski", "V"), ("coz", "V"), ("ek", "V"), ("eski", "D"), ("coz", "D"), ("ek", "D"), ("kelime", "D")]
    adlar = [(yontem, tur, kosul) for kosul in kalipli for yontem, tur in yontemler]
    with ProcessPoolExecutor(3) as p:
        hazir = list(p.map(_hazirla, [(yontem, akislar[tur][kosul]) for yontem, tur, kosul in adlar]))
    girdiler = {"_".join(ad): x for ad, (x, _) in zip(adlar, hazir)}
    bilgi = {"_".join(ad): b for ad, (_, b) in zip(adlar, hazir)}

    d = dict(np.load(K / f"data/onbellek/{kume}.npz"))
    sozluk = dict(np.load(K / "data/onbellek/sozluk.npz"))
    bilinmeyen = (sozluk["y"] >= 226) & (sozluk["y"] % 2 == 1)  # eğitimde görülmeyen, 226 kelime dışı işaretler
    girdiler.update(sabit=d["sabit"], ayna=d["ayna"], karma=d["karma"], oov=sozluk["sabit"][bilinmeyen])
    np.savez(CIKTI / "son_girdi.npz", **girdiler, y=d["y"], ad=d["ad"])
    with open(CIKTI / "son_bilgi.pkl", "wb") as f:
        pickle.dump((kalipli, kalip_disi, bilgi), f)
    print({ad: len(x) for ad, x in girdiler.items()})


def yuzde(x, basamak=1):
    return round(100 * float(np.mean(x)), basamak)


def tek_kelime_olc(P, y):
    s = {kume: yuzde(P[kume].argmax(1) == y, 2) for kume in ("sabit", "ayna", "karma")}
    kabul = P["sabit"].max(1) >= KELIME_ESIGI
    s["kabul_.6"] = yuzde(kabul)
    s["kabulde_dogru"] = yuzde((P["sabit"].argmax(1) == y)[kabul])
    s["bilinmeyeni_kelime_sanma"] = yuzde(P["oov"].max(1) >= KELIME_ESIGI)
    return s


def _iki_asamali(akislar, tur, kosul, bilgi, P, esik):
    """Uygulamadaki gibi: ilk çözüm eşiği geçmezse ek kesimli çözüm de denenir, puanı yüksek olan alınır."""
    import cozucu
    coz, ek = f"coz_{tur}_{kosul}", f"ek_{tur}_{kosul}"
    dogru1, puan1 = cozucu.olc(akislar, bilgi[coz], P[coz], cozucu.SECILEN)
    dogru2, puan2 = cozucu.olc(akislar, bilgi[ek], P[ek], cozucu.EK_KESIMLI)
    ilki = (puan1 >= esik) | (puan1 >= puan2)
    return np.where(ilki, dogru1, dogru2), np.where(ilki, puan1, puan2)


def kosul_olc(kosul, kalipli, kalip_disi, bilgi, P, esik):
    import akis
    import cozucu
    from kelime_akis import kelime_dizisi

    def beklemeyle(tur):
        """Akış başına, bekleme süresine göre ayrılmış işaretlerin olasılıkları."""
        ad = f"eski_{tur}_{kosul}"
        return [P[ad][b] if len(b) else np.zeros((0, 226)) for b in bilgi[ad]]

    kalipli_P, disi_P = beklemeyle("V"), beklemeyle("D")
    kurulan = [akis.kaliba_uydur(p) for p in kalipli_P]
    eski_dogru = [k is not None and akis.CUMLE[k] == akis.CUMLE[tuple(gercek)]
                  for k, (gercek, _, _) in zip(kurulan, kalipli)]
    eski_yanlis = [k is not None and not dogru for k, dogru in zip(kurulan, eski_dogru)]

    dogru, puan = _iki_asamali(kalipli, "V", kosul, bilgi, P, esik)
    _, disi_puan = _iki_asamali(kalip_disi, "D", kosul, bilgi, P, esik)

    kelime_ad = f"kelime_D_{kosul}"
    diziler = []
    for bolumler in bilgi[kelime_ad]:
        dizi = []
        for n, adaylar, sureler, bas in bolumler:
            log_p = np.log(P[kelime_ad][bas:bas + len(adaylar)] + 1e-4)
            dizi += kelime_dizisi(n, adaylar, sureler, log_p, cozucu.SECILEN)
        diziler.append(dizi)
    gercek_diziler = [list(gercek) for gercek, _, _ in kalip_disi]

    return dict(
        eski_cumle=yuzde(eski_dogru),
        eski_yanlis=yuzde(eski_yanlis),
        eski_uydurma=yuzde([akis.kaliba_uydur(p) is not None for p in disi_P]),
        yeni_cumle=yuzde(dogru & (puan >= esik)),
        yeni_yanlis=yuzde(~dogru & (puan >= esik)),
        yeni_uydurma=yuzde(disi_puan >= esik),
        eski_kelime=yuzde([g == [int(k) for k in p.argmax(1)] for g, p in zip(gercek_diziler, disi_P)]),
        yeni_kelime=yuzde([g == dizi for g, dizi in zip(gercek_diziler, diziler)]),
    )


def _tablo(basliklar, satirlar):
    yaz = lambda hucreler: "| " + " | ".join(map(str, hucreler)) + " |"
    return [yaz(basliklar), "|" + "---|" * len(basliklar), *map(yaz, satirlar)]


def rapor_yaz(sonuclar, kosullar):
    """SONUC.json yalnızca bu modelleri, SONUC.md uygulamadaki modelin sonucunu da (referans.json) içerir."""
    (K / "SONUC.json").write_text(json.dumps(sonuclar, indent=1), encoding="utf-8")
    referans = K / "ml/cumle/referans.json"
    hepsi = {**(json.loads(referans.read_text(encoding="utf-8")) if referans.exists() else {}), **sonuclar}
    satirlar = [
        "# Test sonucu (%)", "",
        "AUTSL test, eğitimde olmayan 6 kişi. Cümleler test kliplerinin birleştirilmesiyle kuruldu, "
        "gerçek kesintisiz işaretleme değildir.", "",
        *_tablo(["model", *TEK_KELIME_BASLIK.values()],
                [[ad, *(s[k] for k in TEK_KELIME_BASLIK)] for ad, s in hepsi.items()]), "",
        *_tablo(["model", "akış", *CUMLE_BASLIK.values()],
                [[ad, kosul, *(s[kosul][k] for k in CUMLE_BASLIK)] for ad, s in hepsi.items() for kosul in kosullar]),
    ]
    (K / "SONUC.md").write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    print("SONUC.md yazildi")


def olc(esik, adlar):
    with open(CIKTI / "son_bilgi.pkl", "rb") as f:
        kalipli, kalip_disi, bilgi = pickle.load(f)
    y = np.load(CIKTI / "son_girdi.npz")["y"]
    sonuclar = {}
    for ad in adlar:
        with open(CIKTI / f"son_P_{ad}.pkl", "rb") as f:
            P = pickle.load(f)
        s = tek_kelime_olc(P, y)
        print("==", ad, s)
        for kosul in kalipli:
            s[kosul] = kosul_olc(kosul, kalipli[kosul], kalip_disi[kosul], bilgi, P, esik)
            print(f"   {kosul:13}", s[kosul], flush=True)
        sonuclar[ad] = s
    rapor_yaz(sonuclar, list(kalipli))


def main():
    CIKTI.mkdir(exist_ok=True)
    adim, *ek = sys.argv[1:] or [""]
    if adim == "hazirla":
        hazirla(ek[0] if ek else "test")
    elif adim == "torch":
        torch_tahmin(ek)
    elif adim == "tahmin":
        tflite_tahmin(ek)
    elif adim == "olc":
        olc(float(ek[1]), ek[2:])  # ek[0] küme adıdır; ölçülecek küme hazirla'da belirlenir
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
