# TİD Deneme (Android uygulaması)

Telefon kamerasından Türk İşaret Dili kelimelerini ve kısa cümleleri tanıyan uygulama. Arayüz Flutter, kamera ve
model Kotlin tarafındadır. Görüntü telefondan çıkmaz.

## Derleme

MediaPipe `.task` dosyaları repoda yoktur; nereden alınacağı [ml/README.md](../ml/README.md) dosyasında yazar.

```bash
flutter analyze
flutter test
flutter build apk --release
```

## Dosyalar

| Dosya | İş |
|---|---|
| `lib/tanima_ekrani.dart` | Tanı sekmesi: kelime, cümle ve sürekli mod |
| `lib/durum.dart` | ekranların paylaştığı durum, Kotlin ile konuşan kanallar |
| `lib/cozucu.dart` | kayıttaki işaretleri ayırıp cümle bulan çözücü (Python karşılığı `ml/cumle/cozucu.py`) |
| `lib/kalip.dart` | cümle kalıpları (`assets/kaliplar.json`) |
| `lib/iskelet.dart`, `lib/cumle_hareketi.dart`, `lib/hareket_sayfasi.dart` | örnek hareketi çizme, cümle hareketi kurma, gösterme |
| `lib/gonullu_testi.dart` | gönüllü testi; kayıtlar bilgisayarda `ml/live_analysis.py` ile incelenir |
| `CameraPlatformView.kt`, `LandmarkPipeline.kt` | kamera, el ve gövde noktaları, kayıt |
| `SignClassifier.kt` | ön işleme ve model |
| `SegmentTracker.kt`, `OtoBitis.kt` | sürekli modda bölütleme, gönüllü testinde kaydın kendiliğinden bitmesi |
