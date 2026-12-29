import 'package:flutter/material.dart';

import 'durum.dart';
import 'hareket_sayfasi.dart';
import 'iskelet.dart';
import 'kalip.dart';

/// Cümle modunun kurabildiği bütün cümleler; dokununca işaretleri görünür, cümle ya da tek işaret izlenebilir.
class CumleListesi extends StatefulWidget {
  const CumleListesi({super.key});

  @override
  State<CumleListesi> createState() => _CumleListesiState();
}

class _CumleListesiState extends State<CumleListesi> {
  String _ara = '';

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: durum,
    builder: (_, _) {
      final q = sadelestir(_ara.trim());
      // Ayni cumle "BEN" ile de soylenebiliyorsa yalnizca kisa hali listelenir.
      final tek = <String, Cumle>{};
      for (final c in durum.motor?.cumleler ?? const <Cumle>[]) {
        tek.putIfAbsent(c.metin, () => c);
      }
      final liste = [
        for (final c in tek.values)
          if (q.isEmpty || sadelestir(c.metin).contains(q)) c,
      ];
      return Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
            child: SearchBar(
              hintText: '${tek.length} cümle içinde ara',
              leading: const Icon(Icons.search),
              onChanged: (s) => setState(() => _ara = s),
            ),
          ),
          Expanded(
            child: ListView.builder(
              itemCount: liste.length,
              itemBuilder: (_, k) {
                final c = liste[k];
                return ExpansionTile(
                  key: ValueKey(c.metin),
                  title: Text(c.metin),
                  subtitle: Text(c.isaretler.map((i) => durum.isaretler[i]).join(' → ')),
                  childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
                  expandedAlignment: Alignment.centerLeft,
                  children: [
                    Wrap(
                      spacing: 8,
                      children: [
                        if (c.isaretler.length > 1 && Referans.hazir)
                          ActionChip(
                            avatar: const Icon(Icons.playlist_play, size: 18),
                            label: const Text('Cümleyi izle'),
                            onPressed: () =>
                                Navigator.of(context).push(MaterialPageRoute(builder: (_) => CumleDetayi(cumle: c))),
                          ),
                        for (final i in c.isaretler)
                          ActionChip(
                            avatar: const Icon(Icons.play_circle_outline, size: 18),
                            label: Text(durum.isaretler[i]),
                            onPressed: () =>
                                Navigator.of(context).push(MaterialPageRoute(builder: (_) => IsaretDetayi(sinif: i))),
                          ),
                      ],
                    ),
                  ],
                );
              },
            ),
          ),
        ],
      );
    },
  );
}
