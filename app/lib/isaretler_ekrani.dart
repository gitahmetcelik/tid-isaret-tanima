import 'package:flutter/material.dart';

import 'cumle_listesi.dart';
import 'durum.dart';
import 'gonullu_testi.dart';
import 'hareket_sayfasi.dart';

/// Modelin tanidigi 226 isaret: arama ve her isaretin ornek hareketi.
class IsaretlerEkrani extends StatefulWidget {
  const IsaretlerEkrani({super.key});

  @override
  State<IsaretlerEkrani> createState() => _IsaretlerEkraniState();
}

class _IsaretlerEkraniState extends State<IsaretlerEkrani> {
  String _ara = '';

  void _hakkinda() => showAboutDialog(
    context: context,
    applicationName: 'TİD Tanıma',
    applicationVersion: '1.0',
    applicationIcon: const Icon(Icons.sign_language, size: 40),
    children: const [
      Text(
        'Telefon kamerasından Türk İşaret Dili kelimelerini tanıyıp yazıya çeviren, internetsiz çalışan '
        'uygulama (arayüz denemesi). Erciyes Üniversitesi Bilgisayar Mühendisliği bitirme projesi.\n\n'
        'El ve gövde noktaları MediaPipe ile çıkarılır, 1B-CNN + Transformer modeli (LiteRT, int8, 6,1 MB, ayna görüntüsüne dayanıklı) AUTSL veri setindeki '
        '226 işareti tanır. Kamera görüntüsü cihazdan çıkmaz.',
      ),
    ],
  );

  @override
  Widget build(BuildContext context) {
    return DefaultTabController(
      length: 2,
      child: Scaffold(
        appBar: AppBar(
          title: const Text('İşaretler'),
          bottom: const TabBar(
            tabs: [
              Tab(text: 'Kelimeler'),
              Tab(text: 'Cümleler'),
            ],
          ),
          actions: [
            IconButton(
              tooltip: 'Gönüllü testi',
              icon: const Icon(Icons.assignment_outlined),
              onPressed: () => Navigator.of(context).push(MaterialPageRoute(builder: (_) => const GonulluTesti())),
            ),
            IconButton(tooltip: 'Hakkında', icon: const Icon(Icons.info_outline), onPressed: _hakkinda),
          ],
        ),
        body: TabBarView(
          children: [
            ListenableBuilder(
              listenable: durum,
              builder: (_, _) {
                final q = sadelestir(_ara.trim());
                final liste = [
                  for (var i = 0; i < durum.isaretler.length; i++)
                    if (q.isEmpty || sadelestir(durum.isaretler[i]).contains(q)) i,
                ]..sort((a, b) => siraAnahtari(durum.isaretler[a]).compareTo(siraAnahtari(durum.isaretler[b])));
                return Column(
                  children: [
                    Padding(
                      padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
                      child: SearchBar(
                        hintText: '${durum.isaretler.length} işaret içinde ara',
                        leading: const Icon(Icons.search),
                        onChanged: (s) => setState(() => _ara = s),
                      ),
                    ),
                    Expanded(
                      child: ListView.builder(
                        itemCount: liste.length,
                        itemBuilder: (_, k) {
                          final i = liste[k];
                          return ListTile(
                            title: Text(durum.isaretler[i]),
                            trailing: const Icon(Icons.play_circle_outline),
                            onTap: () =>
                                Navigator.of(context).push(MaterialPageRoute(builder: (_) => IsaretDetayi(sinif: i))),
                          );
                        },
                      ),
                    ),
                  ],
                );
              },
            ),
            const CumleListesi(),
          ],
        ),
      ),
    );
  }
}
