"""Eğitilmiş modeli telefona çevirir: cikti/<ad>_fp32.tflite ve cikti/<ad>_int8.tflite

    1) .venv ortamında:          python ml/cumle/tflite_cevir.py disa <ad>    ağırlıklar + torch çıktıları
    2) .venv-convert ortamında:  python ml/cumle/tflite_cevir.py cevir <ad>   Keras'ta kurar, çevirir, karşılaştırır

Girdi [1, 64, 100], çıktı [1, 227] logit (227. = tek bir işaret değil). İki adımın ayrı olmasının nedeni PyTorch ile
TensorFlow'un ayrı ortamlarda durmasıdır.
"""
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

K = Path(__file__).resolve().parents[2]
CIKTI = K / "cikti"
BAS_SAYISI = 4  # egitim.Model ile aynı
KARE = 32       # evrişimden sonra kalan zaman adımı


def disa_aktar(ad, kume):
    import torch
    import egitim
    kayit = torch.load(K / "checkpoints" / f"{ad}.pt", map_location="cpu")
    d = dict(np.load(K / "data/onbellek" / f"{kume}.npz"))
    model = egitim.yukle_model(ad)
    with torch.no_grad():
        z = torch.cat([model(torch.tensor(d["sabit"][i:i + 512], device=egitim.dev))
                       for i in range(0, len(d["y"]), 512)]).cpu().numpy()
    agirliklar = {k.replace(".", "__"): v.numpy() for k, v in kayit["state"].items()}
    ayar = kayit["ayar"]
    np.savez(CIKTI / f"{ad}_w.npz", **agirliklar, D=ayar["d"], KAT=ayar["katman"], EK=ayar["ek"])
    np.savez(CIKTI / f"{ad}_ref.npz", x=d["sabit"], y=d["y"], z=z)
    print("torch dogruluk", (z.argmax(1) == d["y"]).mean())


def keras_modeli(W):
    """egitim.Model'in Keras karşılığı, ağırlıkları yüklenmiş."""
    import keras
    import tensorflow as tf
    from keras import layers
    d, katman_sayisi, bas_boyutu = int(W["D"]), int(W["KAT"]), int(W["D"]) // BAS_SAYISI

    def gelu(t):
        return keras.activations.gelu(t, approximate=False)

    class Ozellik(layers.Layer):
        """egitim.Ozellik: bileğe göre el şekli ve kareden kareye hareket."""

        def call(self, x):
            el1, el2 = x[:, :, :42], x[:, :, 42:84]
            bilek = tf.concat([tf.tile(el1[:, :, :2], [1, 1, 21]), tf.tile(el2[:, :, :2], [1, 1, 21])], -1)
            hiz = tf.concat([x[:, :1, :98] * 0., x[:, 1:, :98] - x[:, :-1, :98]], 1)
            return tf.concat([x, (x[:, :, :84] - bilek) * 3., hiz * 3.], -1)

    class Konum(layers.Layer):
        """Sinüs/kosinüs konum kodlaması."""

        def call(self, x):
            adim = np.exp(np.arange(0, d, 2, dtype=np.float32) * (-math.log(10000.) / d))
            aci = np.arange(KARE, dtype=np.float32)[:, None] * adim
            kod = np.zeros((1, KARE, d), np.float32)
            kod[0, :, 0::2], kod[0, :, 1::2] = np.sin(aci), np.cos(aci)
            return x + tf.constant(kod)

    giris = keras.Input((64, 100))
    x = Ozellik()(giris) if bool(W["EK"]) else giris
    evrisimler = []
    for kanal, cekirdek, atlama in [(d // 2, 5, 1), (d, 3, 2), (d, 3, 1)]:
        if atlama == 2:  # torch iki yana eşit dolgu koyar, Keras'ın "same" dolgusu farklıdır
            x = layers.ZeroPadding1D(1)(x)
        evrisim = layers.Conv1D(kanal, cekirdek, strides=atlama, padding="valid" if atlama == 2 else "same")
        norm = layers.BatchNormalization(epsilon=1e-5)
        x = layers.Activation(gelu)(norm(evrisim(x)))
        evrisimler.append((evrisim, norm))
    x = Konum()(x)
    katmanlar = []
    for _ in range(katman_sayisi):
        norm1, norm2 = layers.LayerNormalization(epsilon=1e-5), layers.LayerNormalization(epsilon=1e-5)
        dikkat = layers.MultiHeadAttention(BAS_SAYISI, bas_boyutu)
        ileri1, ileri2 = layers.Dense(2 * d, activation=gelu), layers.Dense(d)
        y = norm1(x)
        x = layers.Add()([x, dikkat(y, y)])
        x = layers.Add()([x, ileri2(ileri1(norm2(x)))])
        katmanlar.append((norm1, norm2, dikkat, ileri1, ileri2))
    son_norm, cikis = layers.LayerNormalization(epsilon=1e-5), layers.Dense(len(W["out__bias"]))
    model = keras.Model(giris, cikis(son_norm(layers.GlobalAveragePooling1D()(x))))

    # Ağırlıkların yerleşimi iki kütüphanede farklı: yoğun katmanlar devrik, dikkat başlara bölünmüş durur
    for (evrisim, norm), (i, j) in zip(evrisimler, [(0, 1), (4, 5), (7, 8)]):  # egitim.Model.conv içindeki sıralar
        evrisim.set_weights([W[f"conv__{i}__weight"].transpose(2, 1, 0), W[f"conv__{i}__bias"]])
        norm.set_weights([W[f"conv__{j}__{n}"] for n in ("weight", "bias", "running_mean", "running_var")])
    for no, (norm1, norm2, dikkat, ileri1, ileri2) in enumerate(katmanlar):
        def w(ad):
            return W[f"transformer__layers__{no}__{ad}"]

        dikkat_agirliklari = []
        for agirlik, sapma in zip(np.split(w("self_attn__in_proj_weight"), 3), np.split(w("self_attn__in_proj_bias"), 3)):
            dikkat_agirliklari += [agirlik.T.reshape(d, BAS_SAYISI, bas_boyutu), sapma.reshape(BAS_SAYISI, bas_boyutu)]
        dikkat_agirliklari += [w("self_attn__out_proj__weight").T.reshape(BAS_SAYISI, bas_boyutu, d),
                               w("self_attn__out_proj__bias")]
        dikkat.set_weights(dikkat_agirliklari)
        for katman, ad in ((norm1, "norm1"), (norm2, "norm2")):
            katman.set_weights([w(ad + "__weight"), w(ad + "__bias")])
        for katman, ad in ((ileri1, "linear1"), (ileri2, "linear2")):
            katman.set_weights([w(ad + "__weight").T, w(ad + "__bias")])
    son_norm.set_weights([W["norm__weight"], W["norm__bias"]])
    cikis.set_weights([W["out__weight"].T, W["out__bias"]])
    return model


def tflite_calistir(model, girdiler):
    """(logitler, ölçülerle ilgili özet)"""
    import tensorflow as tf
    yorumlayici = tf.lite.Interpreter(model_content=model, num_threads=4)
    yorumlayici.allocate_tensors()
    giris, cikis = yorumlayici.get_input_details()[0], yorumlayici.get_output_details()[0]
    z, baslangic = [], time.time()
    for x in girdiler:
        yorumlayici.set_tensor(giris["index"], x[None])
        yorumlayici.invoke()
        z.append(yorumlayici.get_tensor(cikis["index"])[0])
    ms = 1000 * (time.time() - baslangic) / len(z)
    islemler = sorted({i["op_name"] for i in yorumlayici._get_ops_details()})
    return np.array(z), f"{giris['shape']}->{cikis['shape']}, {ms:.1f} ms\n  islemler {islemler}"


def cevir(ad):
    import tensorflow as tf
    model = keras_modeli(dict(np.load(CIKTI / f"{ad}_w.npz")))
    ref = np.load(CIKTI / f"{ad}_ref.npz")
    x, y, torch_z = ref["x"], ref["y"], ref["z"]
    print("Keras-torch en buyuk fark", np.abs(model.predict(x[:256], verbose=0) - torch_z[:256]).max())
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as gecici:
        kayit = str(Path(gecici) / "m")
        model.export(kayit, input_signature=[tf.TensorSpec([1, 64, 100], tf.float32)], verbose=False)
        for tur in ("fp32", "int8"):
            cevirici = tf.lite.TFLiteConverter.from_saved_model(kayit)
            if tur == "int8":
                cevirici.optimizations = [tf.lite.Optimize.DEFAULT]
            icerik = cevirici.convert()
            (CIKTI / f"{ad}_{tur}.tflite").write_bytes(icerik)
            z, ozet = tflite_calistir(icerik, x)
            print(f"{tur}: {len(icerik) / 1e6:.2f} MB, dogruluk {(z.argmax(1) == y).mean():.4f} "
                  f"(torch {(torch_z.argmax(1) == y).mean():.4f}), "
                  f"ayni tahmin {(z.argmax(1) == torch_z.argmax(1)).mean():.4f}, {ozet}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("disa", "cevir"):
        sys.exit(__doc__)
    CIKTI.mkdir(exist_ok=True)
    if sys.argv[1] == "disa":
        disa_aktar(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "test")
    else:
        cevir(sys.argv[2])
