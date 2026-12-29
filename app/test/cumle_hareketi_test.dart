import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:tid_app/cumle_hareketi.dart';
import 'package:tid_app/iskelet.dart';
import 'package:tid_app/kalip.dart';

double _enYukari(List<double> v) => min(v[95], v[97]);

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  late List<String> kelimeler;
  late List<Cumle> cumleler;

  setUpAll(() async {
    await Referans.yukle();
    kelimeler = [
      for (final l in File('android/app/src/main/assets/signs.csv').readAsLinesSync().skip(1)) l.split(',')[1],
    ];
    cumleler = KalipMotoru(jsonDecode(File('assets/kaliplar.json').readAsStringSync()) as Map, kelimeler).cumleler;
  });

  test('aynalamak iki kez yapilinca kayda geri doner', () {
    for (final v in Referans.hareket(kelimeler.indexOf('yorgun'))) {
      expect(CumleHareketi.aynala(CumleHareketi.aynala(v)), v);
    }
  });

  test('butun cumlelerde kelime gecisleri yumusak, eller arada inmiyor', () {
    for (final c in cumleler) {
      final h = CumleHareketi.isaretlerden(c.isaretler);
      expect(h.kareler.length, h.sira.length);
      expect(h.sira.toSet().length, c.isaretler.length, reason: c.metin);
      for (var k = 1; k < h.kareler.length; k++) {
        if (h.sira[k] == h.sira[k - 1]) continue;
        // Kelime degisirken bilekler bir karede en cok 0,45 omuz genisligi yol alir
        for (var i = 94; i < 98; i += 2) {
          final yol = sqrt(
            pow(h.kareler[k][i] - h.kareler[k - 1][i], 2) + pow(h.kareler[k][i + 1] - h.kareler[k - 1][i + 1], 2),
          );
          expect(yol, lessThan(.45), reason: '${c.metin} kare $k');
        }
      }
      if (c.isaretler.length < 2) continue;
      // Gecisin ortasinda el, kelimelerin kendi dinlenme yuksekligine kadar inmez
      final dinlenme = c.isaretler.map((s) => Referans.hareket(s).map(_enYukari).reduce(max)).reduce(max);
      for (var k = 1; k < h.sira.length; k++) {
        if (h.sira[k] != h.sira[k - 1]) expect(_enYukari(h.kareler[k]), lessThan(dinlenme), reason: c.metin);
      }
    }
  });

  test('tek elli isaretler cumle boyunca ayni elle yapilir', () {
    var ters = 0;
    for (final c in cumleler) {
      final h = CumleHareketi.isaretlerden(c.isaretler);
      final eller = <int>{};
      for (final i in c.isaretler.indexed.map((e) => e.$1)) {
        final ham = CumleHareketi.baskinEl(Referans.hareket(c.isaretler[i]));
        if (ham.abs() < .5) continue; // iki elli ya da belirsiz
        final kareler = [
          for (final (k, v) in h.kareler.indexed)
            if (h.sira[k] == i) v,
        ];
        final y1 = kareler.map((v) => v[95]).reduce(min), y2 = kareler.map((v) => v[97]).reduce(min);
        eller.add(y1 < y2 ? 0 : 1);
        if ((ham > 0) != (y1 < y2)) ters++;
      }
      expect(eller.length, lessThan(2), reason: c.metin);
    }
    expect(ters, greaterThan(0), reason: 'en az bir isaret aynalanmis olmali');
  });
}
