"""Modelin kendisi ve eğitimi. Uygulamadaki modelin tarifi calistir.py'dedir; genelde oradan çağrılır.

    python ml/cumle/egitim.py --ad deneme --epochs 1

--sozluk yok   : yalnızca AUTSL
--sozluk yari  : sözlük kelimelerinin yarısı eğitime, öteki yarısı ölçüme (seçim aşaması)
--sozluk tam   : hepsi eğitime (son model)
--red 1 / 2    : 227. sınıf "tek bir işaret değil" + akış parçaları (2: çözücünün ürettiği parçalar da)
--val_dahil    : AUTSL doğrulama kümesi de eğitime girer (yalnızca ayarlar seçildikten sonra)

Test kümesi burada hiç ölçülmez; onun için son_test.py var.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K = Path(__file__).resolve().parents[2]
dev = "cuda"
KELIME = 226  # AUTSL kelime sayısı; "tek bir işaret değil" sınıfının numarası da budur

# Aynalama: iki el yer değiştirir, gövdenin sol ve sağ noktaları değişir, x'in işareti döner
AYNA_SIRA = torch.tensor(
    list(range(42, 84)) + list(range(0, 42))
    + [84 + 2 * nokta + eksen for nokta in (0, 2, 1, 4, 3, 6, 5) for eksen in (0, 1)]
    + [99, 98], device=dev)
AYNA_ISARET = torch.tensor([-1., 1.] * 49 + [1., 1.], device=dev)


class Havuz:
    """Değişken uzunluklu bütün kayıtlar ekran kartı belleğinde durur; istenen örnekler artırılarak verilir.

    features.augment'in toplu çalışan karşılığıdır. Rastgele sayıların çekilme sırası sonucu belirler:
    değişirse aynı tohum başka bir model üretir.
    """

    def __init__(self, parcalar):
        self.x = torch.cat([torch.tensor(p["x"]) for p in parcalar]).to(dev)
        self.boy = torch.tensor(np.concatenate([p["boy"] for p in parcalar]), device=dev)
        self.bas = torch.cumsum(self.boy, 0) - self.boy
        self.y = torch.tensor(np.concatenate([p["y"] for p in parcalar]), device=dev)

    def ver(self, i, kare=64):
        """i numaralı kayıtlardan artırılmış (girdiler [B, kare, 100], etiketler)."""
        B = len(i)
        boy = self.boy[i]

        def rastgele(*boyut):
            return torch.rand(B, *boyut, device=dev)

        def yarisinda():
            return rastgele() < .5

        # Zaman: başta ve sonda eller aşağıda bekleme, kare atlama (düşük FPS), uçlardan kırpma
        beklemeli = yarisinda().float()
        on = (boy * rastgele() * .4 * yarisinda() * beklemeli).long()
        arka = (boy * rastgele() * .4 * yarisinda() * beklemeli).long()
        toplam = on + boy + arka
        adim = torch.tensor([1, 1, 2, 3], device=dev)[torch.randint(4, (B,), device=dev)]
        kayma = (rastgele() * adim).long()
        kalan = (toplam - kayma + adim - 1) // adim
        cok_kisa = kalan < 8  # seyreltince 8 kareden az kalıyorsa seyreltme
        adim = torch.where(cok_kisa, 1, adim)
        kayma = torch.where(cok_kisa, 0, kayma)
        kalan = torch.where(cok_kisa, toplam, kalan)
        en_cok_kirp = kalan // 10
        ilk = (rastgele() * (en_cok_kirp + 1)).long()
        son = kalan - (rastgele() * (en_cok_kirp + 1)).long()

        # 64 kareye doğrusal örnekleme: her çıktı karesi iki komşu kareden gelir
        konum = ilk[:, None] + torch.linspace(0, 1, kare, device=dev)[None] * (son - ilk - 1)[:, None]
        alt = konum.floor().long()
        ust = torch.minimum(alt + 1, (son - 1)[:, None])
        w = (konum - alt)[..., None]

        # Bozulmalar kare başına önceden üretilir ki iki kez okunan kare aynı gürültüyü alsın
        M = int(toplam.max())
        kayip_orani = yarisinda().float() * rastgele() * .3
        el_kaldi = (torch.rand(B, M, 2, device=dev) > kayip_orani[:, None, None]).float()
        titreme = yarisinda().float() * rastgele() * .04
        gurultu = torch.randn(B, M, 98, device=dev) * titreme[:, None, None]
        bekleme_gurultusu = torch.randn(B, M, 14, device=dev) * .01

        def oku(j):
            f = kayma[:, None] + adim[:, None] * j  # bekleme dahil kare numarası
            g = f - on[:, None]                     # kaydın kendi kare numarası
            kayitta = ((g >= 0) & (g < boy[:, None])).float()[..., None]
            v = self.x[self.bas[i][:, None] + g.clamp(min=0).minimum(boy[:, None] - 1)].float()

            def kareden(z):
                return z.gather(1, f[..., None].expand(-1, -1, z.shape[2]))

            gorunen = v[..., 98:] * kayitta * kareden(el_kaldi)
            n = kareden(gurultu)
            eller = (v[..., :84] + n[..., :84]) * gorunen.repeat_interleave(42, -1)
            govde = v[..., 84:98] + n[..., 84:] + kareden(bekleme_gurultusu) * (1 - kayitta)
            return torch.cat([eller, govde, gorunen], -1)

        v = oku(alt) * (1 - w) + oku(ust) * w
        gorunen = (v[..., 98:] > .5).float()

        # Görüntü: aynalama, ±10 derece döndürme, ölçek, kaydırma, dikey esnetme
        aynali = yarisinda()[:, None, None]
        v = torch.where(aynali, v[..., AYNA_SIRA] * AYNA_ISARET, v)
        gorunen = torch.where(aynali, gorunen.flip(-1), gorunen)
        aci = (rastgele() * 20 - 10) * math.pi / 180
        cos, sin = aci.cos()[:, None, None], aci.sin()[:, None, None]
        noktalar = v[..., :98].unflatten(-1, (49, 2))
        x, y = noktalar[..., 0], noktalar[..., 1]
        olcek = .9 + .2 * rastgele()
        kaydirma = torch.randn(B, 2, device=dev) * .05
        yeni_x = (x * cos - y * sin) * olcek[:, None, None] + kaydirma[:, :1, None]
        yeni_y = (x * sin + y * cos) * (olcek * (.7 + .6 * rastgele()))[:, None, None] + kaydirma[:, 1:, None]
        noktalar = torch.stack([yeni_x, yeni_y], -1).flatten(-2)
        eller = noktalar[..., :84] * gorunen.repeat_interleave(42, -1)
        return torch.cat([eller, noktalar[..., 84:], gorunen], -1), self.y[i]


class Ozellik(nn.Module):
    """Girdiden modelin içinde türetilen ek özellikler: bileğe göre el şekli ve kareden kareye hareket."""

    def forward(self, x):
        eller = x[..., :84].unflatten(-1, (42, 2))
        bilek = torch.cat([eller[..., :1, :].expand(-1, -1, 21, -1), eller[..., 21:22, :].expand(-1, -1, 21, -1)], -2)
        hiz = F.pad(x[:, 1:, :98] - x[:, :-1, :98], (0, 0, 1, 0))
        return torch.cat([x, (eller - bilek).flatten(-2) * 3, hiz * 3], -1)


class Model(nn.Module):
    """1B-CNN + Transformer. Katman adları kayıtlı ağırlıklarda geçer, değiştirilirse eski modeller açılmaz."""

    def __init__(self, n_cls, d=256, katman=2, bas=4, drop=.1, ek=False):
        super().__init__()
        self.oz = Ozellik() if ek else nn.Identity()
        giris, c = 282 if ek else 100, d // 2
        self.conv = nn.Sequential(
            nn.Conv1d(giris, c, 5, padding=2), nn.BatchNorm1d(c), nn.GELU(), nn.Dropout(drop),
            nn.Conv1d(c, d, 3, padding=1, stride=2), nn.BatchNorm1d(d), nn.GELU(),
            nn.Conv1d(d, d, 3, padding=1), nn.BatchNorm1d(d), nn.GELU())
        adim = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.) / d))
        aci = torch.arange(32.)[:, None] * adim
        self.register_buffer("pe", torch.stack([aci.sin(), aci.cos()], -1).flatten(1)[None], persistent=False)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, bas, d * 2, drop, "gelu", batch_first=True, norm_first=True),
            katman, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.son = nn.Dropout(drop)
        self.out = nn.Linear(d, n_cls)

    def forward(self, x):
        h = self.conv(self.oz(x).transpose(1, 2)).transpose(1, 2)
        return self.out(self.son(self.norm(self.transformer(h + self.pe).mean(1))))


def model_kur(n_cls, ayar):
    return Model(n_cls, ayar["d"], ayar["katman"], 4, ayar["drop"], ayar["ek"]).to(dev)


def yukle_model(ad):
    kayit = torch.load(K / "checkpoints" / f"{ad}.pt", map_location=dev)
    model = model_kur(len(kayit["state"]["out.bias"]), kayit["ayar"])
    model.load_state_dict(kayit["state"])
    return model.eval()


def _logitler(model, x):
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            yield model(torch.tensor(x[i:i + 1024], device=dev, dtype=torch.float32))


def tahmin(model, x):
    """Yalnızca 226 kelime arasındaki olasılıklar (toplamı 1)."""
    return torch.cat([z[:, :KELIME].softmax(1) for z in _logitler(model, x)]).cpu().numpy()


def tahmin_tam(model, x):
    """Uygulamadaki gibi: "tek bir işaret değil" payı kelimelere dağıtılmaz, toplam 1'den az olabilir."""
    return torch.cat([z.softmax(1)[:, :KELIME] for z in _logitler(model, x)]).cpu().numpy()


def ayarlari_oku():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=.01)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--katman", type=int, default=2)
    ap.add_argument("--drop", type=float, default=.1)
    ap.add_argument("--ek", action="store_true", help="Ozellik katmani")
    ap.add_argument("--mixup", type=float, default=0.)
    ap.add_argument("--sozluk", choices=["yok", "yari", "tam"], default="yok")
    ap.add_argument("--sozluk_kat", type=int, default=8, help="sozluk videolarinin epoch basina tekrari")
    ap.add_argument("--diger", type=int, default=0, help="AUTSL disi sozluk videolarinin epoch basina tekrari")
    ap.add_argument("--red", type=int, default=0, help="1: isaret degil sinifi (226) + akis parcalari")
    ap.add_argument("--akis_n", type=int, default=24000, help="epoch basina akis parcasi")
    ap.add_argument("--oov", choices=["yari", "tam"], default="yari")
    ap.add_argument("--val_dahil", action="store_true")
    ap.add_argument("--ogretmen", default="", help="virgullu checkpoint adlari: damitma")
    ap.add_argument("--eski_lr", action="store_true", help="son2_s0'daki ogrenme hizi hatasi (akis parcalari sayilmaz)")
    ap.add_argument("--max_adim", type=int, default=0, help="hiz olcumu: bu kadar adimdan sonra dur")
    return ap.parse_args()


def yukle(ad):
    return dict(np.load(K / "data/onbellek" / f"{ad}.npz"))


class EgitimVerisi:
    """Havuz ve her epoch'ta kullanılacak örneklerin listesi. Havuzun sırası: AUTSL, sözlük, akış parçaları."""

    def __init__(self, a):
        train, self.val, self.sozluk = yukle("train"), yukle("val"), yukle("sozluk")
        sozluk_y = self.sozluk["y"]
        parcalar = [train] + ([self.val] if a.val_dahil else []) + [self.sozluk]
        if a.red:
            akis_adlari = ["akis", "akis2"][:a.red]
            parcalar += [yukle(ad + "_train") for ad in akis_adlari]
            if a.val_dahil:
                parcalar += [yukle(ad + "_val") for ad in akis_adlari]
        self.havuz = Havuz(parcalar)

        n_autsl = len(train["y"]) + (len(self.val["y"]) if a.val_dahil else 0)
        cift_kelime = np.isin(sozluk_y, np.arange(0, KELIME, 2))  # "yari"da eğitime giren kelimeler
        egitime = np.zeros(len(sozluk_y), bool)
        if a.sozluk != "yok":
            egitime = (sozluk_y < KELIME) & (cift_kelime if a.sozluk == "yari" else True)
        self.olculen_sozluk = (sozluk_y < KELIME) & ~cift_kelime
        liste = [np.arange(n_autsl),
                 np.repeat(n_autsl + np.where(egitime)[0], a.sozluk_kat),
                 np.repeat(n_autsl + np.where(sozluk_y >= KELIME)[0], a.diger)]
        self.sinif_sayisi = int(sozluk_y.max()) + 1 if a.diger else KELIME + (a.red > 0)
        self.akis_n = 0
        if a.red:
            # AUTSL dışı sözlük kelimeleri de "tek bir işaret değil"; tek numaralılar ölçüm için ayrılır
            self.ilk_akis = n_autsl + len(sozluk_y)
            self.akis_sayisi = len(self.havuz.y) - self.ilk_akis
            self.akis_n = min(a.akis_n, self.akis_sayisi)
            self.havuz.y = torch.where(self.havuz.y >= KELIME, KELIME, self.havuz.y)
            bilinmeyen = (sozluk_y >= KELIME) & ((sozluk_y % 2 == 0) | (a.oov == "tam"))
            liste.append(n_autsl + np.where(bilinmeyen)[0])
        self.liste = np.concatenate(liste)

    def epoch_sirasi(self, rng):
        """Karışık örnek numaraları; akış parçalarından her epoch'ta başka bir bölüm seçilir."""
        liste = self.liste
        if self.akis_n:
            liste = np.concatenate([liste, self.ilk_akis + rng.choice(self.akis_sayisi, self.akis_n, replace=False)])
        return torch.tensor(rng.permutation(liste), device=dev)

    def olc(self, model):
        """val_dahil ile eğitilen modelde bu sayılar başarı ölçüsü değildir."""
        val, y = self.val, self.val["y"]
        r = {ad: float((tahmin(model, val[kume]).argmax(1) == y).mean())
             for ad, kume in (("val", "sabit"), ("ayna", "ayna"), ("karma", "karma"))}
        sira = tahmin(model, self.sozluk["sabit"][self.olculen_sozluk]).argsort(1)[:, ::-1]
        dogru = sira == self.sozluk["y"][self.olculen_sozluk][:, None]
        r["sozluk1"], r["sozluk5"] = float(dogru[:, :1].any(1).mean()), float(dogru[:, :5].any(1).mean())
        return {k: round(100 * v, 2) for k, v in r.items()}


def ema_guncelle(ema, model, adim):
    """Ağırlıkların hareketli ortalaması; kaydedilen model budur."""
    oran = min(.999, (1 + adim) / (10 + adim))
    with torch.no_grad():
        for p, q in zip(ema.state_dict().values(), model.state_dict().values()):
            if p.is_floating_point():
                p.lerp_(q, 1 - oran)
            else:
                p.copy_(q)


def damitma_kaybi(kayip, z, x, ogretmenler):
    with torch.no_grad():
        q = sum((o(x)[:, :KELIME] / 2).softmax(1) for o in ogretmenler) / len(ogretmenler)
    return .3 * kayip - .7 * 4 * (q * (z[:, :KELIME] / 2).log_softmax(1)).sum(1).mean()


def kaydet(a, ema, gecmis, sure):
    agirliklar = {k: v.cpu() for k, v in ema.state_dict().items()}  # son EMA ağırlığı: val'e göre epoch seçilmez
    if not a.red:  # AUTSL dışı ek sınıflar yalnızca eğitime yardım içindir
        agirliklar["out.weight"] = agirliklar["out.weight"][:KELIME].clone()
        agirliklar["out.bias"] = agirliklar["out.bias"][:KELIME].clone()
    torch.save(dict(state=agirliklar, ayar=vars(a), sonuc=gecmis[-1]), K / "checkpoints" / f"{a.ad}.pt")
    (K / "loglar" / f"{a.ad}.json").write_text(json.dumps(dict(ayar=vars(a), gecmis=gecmis, sure=sure), indent=1))


def main():
    a = ayarlari_oku()
    for klasor in ("checkpoints", "loglar"):
        (K / klasor).mkdir(exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    veri = EgitimVerisi(a)
    n_cls = veri.sinif_sayisi
    model, ema = model_kur(n_cls, vars(a)), model_kur(n_cls, vars(a))
    ema.load_state_dict(model.state_dict())
    ogretmenler = [yukle_model(ad) for ad in a.ogretmen.split(",") if ad]

    matrisler = [p for p in model.parameters() if p.ndim > 1]
    digerleri = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=matrisler, weight_decay=a.wd), dict(params=digerleri, weight_decay=0)],
                            lr=a.lr, fused=True)
    # Öğrenme hızı eğitim boyunca bir kez yükselip 0'a iner. Akış parçaları sayılmazsa ortada 0'a inip yeniden yükselir
    epoch_ornegi = len(veri.liste) + (0 if a.eski_lr else veri.akis_n)
    adim_sayisi = a.epochs * (epoch_ornegi // a.batch)
    isinma = min(1000, adim_sayisi // 10)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / isinma) * .5 * (1 + math.cos(math.pi * i / adim_sayisi)))
    print(f"{a.ad}: {len(veri.liste)} ornek/epoch, {n_cls} sinif, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parametre", flush=True)

    rng = np.random.default_rng(a.seed)
    baslangic, adim, gecmis = time.time(), 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        sira = veri.epoch_sirasi(rng)
        toplam_kayip = 0.
        for b in range(0, len(sira) - a.batch + 1, a.batch):
            x, y = veri.havuz.ver(sira[b:b + a.batch])
            hedef = F.one_hot(y, n_cls).float() * .9 + .1 / n_cls  # etiket yumuşatma
            if a.mixup:
                oran = float(rng.beta(a.mixup, a.mixup))
                p = torch.randperm(len(x), device=dev)
                x = oran * x + (1 - oran) * x[p]
                hedef = oran * hedef + (1 - oran) * hedef[p]
            with torch.autocast(dev, dtype=torch.bfloat16):
                z = model(x)
            z = z.float()
            kayip = -(hedef * z.log_softmax(1)).sum(1).mean()
            if ogretmenler:
                kayip = damitma_kaybi(kayip, z, x, ogretmenler)
            opt.zero_grad()
            kayip.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            sch.step()
            adim += 1
            toplam_kayip += kayip.detach()
            ema_guncelle(ema, model, adim)
            if a.max_adim and adim >= a.max_adim:
                print("sn/adim", (time.time() - baslangic) / adim)
                return
        if ep % 10 == 0 or ep in (1, a.epochs):
            r = veri.olc(ema)
            gecmis.append(dict(ep=ep, **r))
            print(f"ep {ep:3d} kayip {float(toplam_kayip) / (len(sira) // a.batch):.3f} {r} "
                  f"{time.time() - baslangic:.0f}sn", flush=True)
    kaydet(a, ema, gecmis, round(time.time() - baslangic))
    print("BITTI", a.ad, gecmis[-1], flush=True)


if __name__ == "__main__":
    main()
