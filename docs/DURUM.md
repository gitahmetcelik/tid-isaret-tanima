# Proje durumu (30 Aralık 2026)

Kısa özet; ayrıntılı plan [PLAN.md](../PLAN.md), kurulum [KURULUM.md](KURULUM.md), model ve cümle modu
[ml/cumle/README.md](../ml/cumle/README.md). Ekim sonundaki devir notu bu dosyanın git geçmişindedir.

## Çalışanlar

| Alan | Durum |
|---|---|
| Kelime tanıma | 226 AUTSL kelimesi. Test (eğitimde olmayan 6 kişi) %92,97, int8 model 6,06 MB |
| Cümle modu | Art arda yapılan işaretlerden kalıplardaki cümleler. Test kliplerinden kurulan benzetimde normal hızda %94,9, eller inmeden %92,1 |
| Bilmediği işaret | 0,6 eşiğinde %10,6'sı yanlışlıkla kelime sanılıyor |
| Uygulama | Kelime, cümle ve sürekli mod, metin, örnek hareketler, gönüllü testi |

## Bilinen sorunlar

1. **Canlı kullanım zayıf.** İlk gönüllü testinde (tek kişi, oturarak, 10 işaret) ilk denemelerin yalnızca 1'i doğruydu,
   tekrarlarla birlikte 27 kayıtta 5. Nedeni ayrılamadı.
2. **Beklemeyi kırpmak bunu çözmüyor.** Mustafa Göktepe'nin önerdiği kırpma, yapay olarak bekleme eklenmiş kliplerde
   işe yarıyor; 27 gerçek kaydın hiçbirinde devreye girmedi, çünkü eller eşiğin üstünde bekliyor. Kişiye göre ayarlanan
   eşik de 5'i ancak 6'ya çıkardı.
3. **Hız hedefi tutmuyor:** 9-11 FPS (hedef en az 15).
4. **Ölçülmeyenler:** uçak modu, birden çok gönüllü, kendiliğinden biten kaydın etkisi, gerçek kesintisiz cümleler.
5. Benzetim cümleleri test kliplerinin birleştirilmesiyle kuruldu; gerçek işaretleme değildir.

## Sıradaki iş

Birkaç kişiyle canlı test: ayakta, 1,5-2 metre uzaktan, en az 10 işaret. Kayıtları almak için:

```bash
adb pull /sdcard/Android/data/tr.edu.erciyes.tid_app.deneme/files/gonullu_testi runs/gonullu_testi
python ml/live_analysis.py runs/gonullu_testi
```

Telefon testleri adb ile de başlatılabilir (sonuç logcat'te): `--ez selftest true` (etiket `TIDSELFTEST`),
`--es videotest <0|1|2>` (etiket `TIDVTEST`). Video testi telefonu ısıtır, bir seferde 10-20 videodan fazlası denenmemeli.
