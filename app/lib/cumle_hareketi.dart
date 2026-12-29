import 'dart:math';

import 'iskelet.dart';

/// Bir cümlenin işaretlerini tek ve kesintisiz bir harekete birleştirir.
///
/// Kelime kayıtlarının her biri eller aşağıdayken başlayıp biter. Olduğu gibi art arda oynatılırsa eller her
/// kelimede inip kalkar; burada aradaki dinlenmeler kesilir ve bir işaretten ötekine yumuşak geçilir. Kayıtlar
/// farklı kişilerden geldiği için bazısı sağ, bazısı sol elle yapılmıştır; cümle boyunca aynı el kullanılsın diye
/// gerekenler aynalanır. Bu yüzden bir işaret, kelime sayfasındaki hâlinin aynadaki görüntüsü olabilir.
class CumleHareketi {
  final List<List<double>> kareler;
  final List<int> sira; // kare başına, cümlenin kaçıncı işareti gösteriliyor

  const CumleHareketi(this.kareler, this.sira);

  static const _gecisKaresi = 9; // yaklaşık 0,4 sn
  static const _hareketPayi = .15; // dinlenme yüksekliğinden bu kadar yukarısı hareket sayılır
  static const _tekElSiniri = .2; // iki elin işi arasındaki fark bundan azsa işaret iki ellidir

  factory CumleHareketi.kur(List<List<List<double>>> isaretler) {
    final agirlik = [for (final h in isaretler) baskinEl(h)];
    final yon = agirlik.fold(0.0, (a, b) => a + b);
    final kareler = <List<double>>[];
    final sira = <int>[];
    for (final (i, ham) in isaretler.indexed) {
      final ters = agirlik[i].abs() > _tekElSiniri && agirlik[i] * yon < 0;
      var h = ters ? [for (final v in ham) aynala(v)] : ham;
      final (ilk, son) = hareketAraligi(h);
      h = h.sublist(i == 0 ? 0 : ilk, i == isaretler.length - 1 ? h.length : son);
      if (i > 0) {
        final onceki = kareler.last;
        for (var k = 1; k <= _gecisKaresi; k++) {
          kareler.add(gecis(onceki, h.first, k / (_gecisKaresi + 1)));
          sira.add(k * 2 <= _gecisKaresi ? i - 1 : i);
        }
      }
      kareler.addAll(h);
      sira.addAll(List.filled(h.length, i));
    }
    return CumleHareketi(kareler, sira);
  }

  static CumleHareketi isaretlerden(List<int> siniflar) =>
      CumleHareketi.kur([for (final s in siniflar) Referans.hareket(s)]);

  // Bir karede: 0-83 eller, 84-97 gövde (5. ve 6. nokta bilekler), 98-99 el görünüyor mu
  static int _bilek(int el) => 84 + 2 * (5 + el);

  /// İşareti hangi el yapıyor: 1 birinci el, -1 ikinci el, 0 ikisi eşit. Bileğin kaldırılması ve yolu birlikte sayılır.
  static double baskinEl(List<List<double>> h) {
    final is_ = [0.0, 0.0];
    for (var el = 0; el < 2; el++) {
      final x = _bilek(el), y = x + 1;
      final alcak = h.map((v) => v[y]).reduce(max);
      for (var k = 0; k < h.length; k++) {
        is_[el] += (alcak - h[k][y]) / h.length;
        if (k > 0) is_[el] += sqrt(pow(h[k][x] - h[k - 1][x], 2) + pow(h[k][y] - h[k - 1][y], 2)) / 4;
      }
    }
    final toplam = is_[0] + is_[1];
    return toplam == 0 ? 0 : (is_[0] - is_[1]) / toplam;
  }

  /// Yatay aynalama: x'in işareti döner, sol ve sağ noktalar yer değiştirir.
  static List<double> aynala(List<double> v) => [
    for (var i = 0; i < 84; i++) i.isEven ? -v[(i + 42) % 84] : v[(i + 42) % 84],
    for (final nokta in const [0, 2, 1, 4, 3, 6, 5]) ...[-v[84 + 2 * nokta], v[85 + 2 * nokta]],
    v[99],
    v[98],
  ];

  /// Ellerin dinlenmede olmadığı bölüm [ilk, son). Eller hiç inmiyorsa kaydın tamamı.
  static (int, int) hareketAraligi(List<List<double>> h) {
    final y = [for (final v in h) min(v[_bilek(0) + 1], v[_bilek(1) + 1])];
    final dinlenme = ([...y]..sort())[(.85 * (y.length - 1)).round()];
    final ilk = y.indexWhere((v) => v < dinlenme - _hareketPayi);
    final son = y.lastIndexWhere((v) => v < dinlenme - _hareketPayi);
    return ilk < 0 || son - ilk < 8 ? (0, h.length) : (ilk, son + 1);
  }

  /// [a] karesinden [b] karesine geçişin [w] (0-1) anı.
  static List<double> gecis(List<double> a, List<double> b, double w) {
    final yumusak = w * w * (3 - 2 * w);
    final a2 = _eksikElleri(a, b), b2 = _eksikElleri(b, a);
    return [
      for (var i = 0; i < 98; i++) a2[i] + (b2[i] - a2[i]) * yumusak,
      for (var el = 98; el < 100; el++) w < .5 ? a[el] : b[el],
    ];
  }

  /// [v]'de görünmeyen el, [diger] karedeki şekliyle [v]'nin bileğine yerleştirilir; yoksa el (0, 0)'a uçar.
  static List<double> _eksikElleri(List<double> v, List<double> diger) {
    final s = [...v];
    for (var el = 0; el < 2; el++) {
      if (v[98 + el] > .5 || diger[98 + el] < .5) continue;
      for (var i = 0; i < 42; i++) {
        final eksen = i % 2;
        s[el * 42 + i] = diger[el * 42 + i] - diger[el * 42 + eksen] + v[_bilek(el) + eksen];
      }
    }
    return s;
  }
}
