"""Uygulamadaki işaret listesi için her kelimenin örnek hareketini dışa aktarır.

Her sınıf için eğitim kümesinden bir video seçilir: modelin doğru ve en emin bildiği, iki elin de
çoğu karede göründüğü örnek. Noktalar eğitimdeki gibi normalize edilir (omuz ortası = 0, omuz
genişliği = 1), ekranda düzgün görünsün diye onarılır (onar), 48 kareye örneklenir ve int16 olarak
(değer x 1000) yazılır. Bu dosya yalnızca ekranda gösterilir, modele girmez.

Cikti: app/assets/reference.bin
    baslik: 'TIDR', sinif sayisi, kare sayisi, kare basina deger sayisi (int32)
    govde : [sinif][kare][100] int16  (84 el + 14 govde + 2 el-var bayragi; siralama to_vec ile ayni)

Ornek:
    python ml/export_reference.py --name gru226
"""
import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from features import ROOT, fix_length, load_split, resample, to_vec
from models import load_checkpoint

FRAMES = 48
EN_UZUN_KAYIP = 10  # 30 FPS'te 0,33 sn
EN_COK_YOL = 0.35  # bilek bir karede en çok bu kadar omuz genişliği yol alır, fazlası sıçramadır


def _bosluklari_doldur(x, var):
    """x[T, ...]: olmayan kareleri komşu karelerden doğrusal doldurur, uçlarda en yakın kareyi tekrarlar."""
    t = np.arange(len(x))
    duz = x.reshape(len(x), -1)
    dolu = np.stack([np.interp(t, t[var], duz[var, i]) for i in range(duz.shape[1])], 1)
    return dolu.reshape(x.shape)


def _kisa_bosluklari_kapat(var):
    """El bulunan iki kare arasındaki kısa kayıplar (en çok EN_UZUN_KAYIP kare) görünür sayılır."""
    var = var.copy()
    gorunen = np.where(var)[0]
    for a, b in zip(gorunen, gorunen[1:]):
        if b - a - 1 <= EN_UZUN_KAYIP:
            var[a:b] = True
    return var


def _karisan_eli_at(var, bilek, kendi_kolu, diger_kol):
    """El modeli bazen kısa süreliğine sağ eli sol, sol eli sağ sayar ve el bir anda öbür tarafa atlar.

    Bileğin izi sıçramalardan bölünür; çok kısa kalan ya da kısa olup öbür kola daha yakın duran parçalar atılır.
    """
    kareler = np.where(var)[0]
    if len(kareler) < 2:
        return var
    yol = np.linalg.norm(np.diff(bilek[kareler], axis=0), axis=1)
    sicrama = yol > EN_COK_YOL * np.minimum(np.diff(kareler), 3)
    parcalar = np.split(kareler, np.where(sicrama)[0] + 1)
    var = var.copy()
    en_uzun = max(map(len, parcalar))
    for parca in parcalar:
        kendine = np.median(np.linalg.norm(bilek[parca] - kendi_kolu[parca], axis=1))
        digerine = np.median(np.linalg.norm(bilek[parca] - diger_kol[parca], axis=1))
        if len(parca) < en_uzun and (len(parca) <= 3 or (len(parca) <= 15 and digerine < kendine)):
            var[parca] = False
    return var


def _ortanca(x, pencere=5):
    """Zaman boyunca kayan ortanca: birkaç karelik sıçramayı siler, hareketi korur."""
    y = pencere // 2
    genis = np.concatenate([x[:1]] * y + [x] + [x[-1:]] * y)
    return np.median(np.stack([genis[i:i + len(x)] for i in range(pencere)]), 0)


def onar(eller, govde, var):
    """Örnek hareketi ekranda göstermek için düzeltir: ([T,2,21,2], [T,7,2], [T,2]).

    Gövde modeli bileği bazen yanlış yere koyuyor ("yorgun"da kol birkaç kare aşağı atlıyordu). El modeli daha
    güvenilir olduğu için kolun ucu, el görünürken elin bileğine bağlanır; el görünmüyorken aradaki fark korunur.
    Elin kısa süre kaybolduğu kareler doldurulur, yoksa örnekleme sırasında el omuz ortasına (0, 0) doğru çekilir.
    """
    eller, govde, var = eller.copy(), govde.copy(), var > .5
    govde[:, 3:] = _ortanca(govde[:, 3:])
    kollar = govde[:, 5:].copy()
    for s in range(2):
        var[:, s] = _karisan_eli_at(var[:, s], eller[:, s, 0], kollar[:, s], kollar[:, 1 - s])
        if not var[:, s].any():
            continue
        eller[:, s] = _bosluklari_doldur(eller[:, s], var[:, s])
        fark = _bosluklari_doldur(eller[:, s, 0] - govde[:, 5 + s], var[:, s])
        var[:, s] = _kisa_bosluklari_kapat(var[:, s])
        govde[:, 5 + s] += fark
    return eller, govde, var.astype(np.float32)


def kareye_ornekle(eller, govde, var):
    """FRAMES karelik model biçimi. Görünmeyen elin noktaları ancak örneklemeden sonra sıfırlanır."""
    var = (resample(var, FRAMES) > 0.5).astype(np.float32)
    return to_vec(resample(eller, FRAMES) * var[:, :, None, None], resample(govde, FRAMES), var)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gru226", help="ornek secimi icin kullanilacak model")
    ap.add_argument("--kp", default=str(ROOT / "data" / "keypoints"))
    ap.add_argument("--data", default=str(ROOT / "data" / "archive (1)"))
    ap.add_argument("--out", default=str(ROOT / "app" / "assets" / "reference.bin"))
    a = ap.parse_args()

    model, ck = load_checkpoint(a.name)
    classes = ck["classes"]
    label_map = {c: i for i, c in enumerate(classes)}
    X, y = load_split(a.kp, "train", label_map, Path(a.data) / "train_labels.csv")
    print(f"egitim: {len(X)} video")

    vecs = np.stack([to_vec(*fix_length(*x)) for x in X])
    with torch.no_grad():
        prob = torch.cat([model(torch.tensor(vecs[i : i + 512])).softmax(1) for i in range(0, len(vecs), 512)]).numpy()

    out = np.zeros((len(classes), FRAMES, 100), np.int16)
    for c in range(len(classes)):
        ids = np.where(y == c)[0]
        hand_ratio = np.array([X[i][2].mean() for i in ids])  # iki elin görünme oranı (0-1)
        p_true = prob[ids, c]
        correct = prob[ids].argmax(1) == c
        score = p_true + 0.5 * hand_ratio + correct  # önce doğru tahmin, sonra güven ve el görünürlüğü
        best = ids[int(np.argmax(score))]
        v = kareye_ornekle(*onar(*X[best]))
        out[c] = np.clip(np.round(v * 1000), -32000, 32000).astype(np.int16)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(b"TIDR" + struct.pack("<3i", len(classes), FRAMES, 100))
        f.write(out.astype("<i2").tobytes())
    xy = out[:, :, :98].reshape(-1, 2) / 1000
    xy = xy[np.abs(xy).sum(1) > 0]
    print(f"yazildi: {a.out} ({Path(a.out).stat().st_size / 1e6:.2f} MB)")
    print("x araligi (%1-%99):", np.percentile(xy[:, 0], [1, 99]).round(2), " y araligi:", np.percentile(xy[:, 1], [1, 99]).round(2))


if __name__ == "__main__":
    main()
