import 'package:flutter/material.dart';

import 'cumle_hareketi.dart';
import 'durum.dart';
import 'iskelet.dart';
import 'kalip.dart';

/// Örnek hareketi büyük gösteren sayfaların ortak kısmı: ayna ve yavaş oynatma seçenekleri, açıklama.
class _HareketSayfasi extends StatefulWidget {
  final String baslik, aciklama;
  final Widget? ust;
  final Widget Function(bool cevir, double hiz) hareket;

  const _HareketSayfasi({required this.baslik, required this.aciklama, required this.hareket, this.ust});

  @override
  State<_HareketSayfasi> createState() => _HareketSayfasiState();
}

class _HareketSayfasiState extends State<_HareketSayfasi> {
  bool _ayna = true;
  bool _yavas = false;

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: Text(widget.baslik)),
    body: ListView(
      padding: const EdgeInsets.all(16),
      children: [
        ?widget.ust,
        // Yatay tablette kare alan ekrandan taşmasın diye genişlik, ekran yüksekliğinin %60'ı ile sınırlı.
        Center(
          child: ConstrainedBox(
            constraints: BoxConstraints(maxWidth: MediaQuery.sizeOf(context).height * 0.6),
            child: Card(
              clipBehavior: Clip.antiAlias,
              child: AspectRatio(
                aspectRatio: 1,
                child: Padding(padding: const EdgeInsets.all(12), child: widget.hareket(!_ayna, _yavas ? 0.5 : 1.0)),
              ),
            ),
          ),
        ),
        const SizedBox(height: 8),
        SwitchListTile(
          title: const Text('Ayna görüntüsü'),
          subtitle: const Text('Açıkken hareketi aynaya bakar gibi görürsünüz; taklit etmesi daha kolaydır.'),
          value: _ayna,
          onChanged: (v) => setState(() => _ayna = v),
        ),
        SwitchListTile(title: const Text('Yavaş oynat'), value: _yavas, onChanged: (v) => setState(() => _yavas = v)),
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
          child: Text(widget.aciklama, style: Theme.of(context).textTheme.bodySmall),
        ),
      ],
    ),
  );
}

/// Tek bir işaretin örnek hareketi.
class IsaretDetayi extends StatelessWidget {
  final int sinif;

  const IsaretDetayi({super.key, required this.sinif});

  @override
  Widget build(BuildContext context) => _HareketSayfasi(
    baslik: durum.isaretler[sinif],
    aciklama:
        'Hareket, AUTSL veri setindeki bir işaretçinin kaydından çıkarılan el ve gövde noktalarıdır. '
        'Renkli çizgiler iki eli, gri çizgiler baş, omuz ve kolları gösterir.',
    hareket: (cevir, hiz) => IskeletAnimasyonu(sinif: sinif, cevir: cevir, hiz: hiz),
  );
}

/// Bir cümlenin işaretleri art arda, eller arada inmeden.
class CumleDetayi extends StatefulWidget {
  final Cumle cumle;

  const CumleDetayi({super.key, required this.cumle});

  @override
  State<CumleDetayi> createState() => _CumleDetayiState();
}

class _CumleDetayiState extends State<CumleDetayi> {
  late final CumleHareketi _hareket = CumleHareketi.isaretlerden(widget.cumle.isaretler);
  final _kare = ValueNotifier(0);

  @override
  void dispose() {
    _kare.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => _HareketSayfasi(
    baslik: widget.cumle.metin,
    aciklama:
        'Tek tek kaydedilmiş işaretler birleştirilerek hazırlandı; gerçek bir cümle kaydı değildir. '
        'Aynı el kullanılsın diye bazı işaretler kelime sayfasındakinin aynadaki hâli olabilir.',
    ust: ValueListenableBuilder(
      valueListenable: _kare,
      builder: (_, kare, _) => Wrap(
        alignment: WrapAlignment.center,
        spacing: 8,
        children: [
          for (final (i, no) in widget.cumle.isaretler.indexed)
            Chip(
              label: Text(durum.isaretler[no]),
              backgroundColor: i == _hareket.sira[kare] ? Theme.of(context).colorScheme.primaryContainer : null,
            ),
        ],
      ),
    ),
    hareket: (cevir, hiz) => HareketOynatici(kareler: _hareket.kareler, cevir: cevir, hiz: hiz, gosterilen: _kare),
  );
}
