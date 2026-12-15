# Colab sonuçları (13 Aralık 2026)

## 12.4 — minimal GRPOTrainer (30 adım, SmolLM2-135M-Instruct, `reward_len` ideal 20 karakter)

| Metrik | İlk 5 adım ort. | Son 5 adım ort. |
|---|---:|---:|
| `reward` | −225,2 | −196,0 |
| `reward_std` | 38,9 | 60,0 |
| `kl` | 0,001 | 0,002 |

KL sıfırdan başlayıp artıyor: model referanstan uzaklaşıyor. 30 adım gösterim içindir; ödül dalgalı ama yükselme eğiliminde. Dosyalar: `12-4/`.

## 12.5 — tam alıştırma (SmolLM2-135M-Instruct + LoRA, 1000 adım, ≈ 3,6 saat, hedef 50 token)

| Ölçüm | Eğitim başı (ilk %10 adım ort.) | Eğitim sonu (son %10 adım ort.) |
|---|---:|---:|
| Ödül (`reward_len`) | −36,3 | −11,4 |
| Kayıp (`loss`) | 0,19 | 0,08 |
| KL | 0,005 | 0,14 |
| `reward_std` | 12,2 | 8,8 |
| Ortalama üretim uzunluğu | 76,7 token | 52,9 token |
| 96 token sınırına takılan oran | %62 | %2 |

**Önce/sonra (10 doğrulama örneği, açgözlü üretim):**

| | Eğitim öncesi | Eğitim sonrası |
|---|---:|---:|
| Ortalama mutlak hata (50 token hedefinden) | 43,2 token | 4,9 token (≈ %89 azaldı) |
| Ortalama uzunluk | 86,4 token | 50,7 token |
| Sınıra takılan örnek | 8/10 | 0/10 |
| İyileşen örnek | | 10/10 |

**Kedi metni (kursun örnek istemi):** eğitim öncesi 146 token, eğitim sonrası 73 token. Anlam korunmuş, metin kısalmış.

**Yorum:** Model, ödülün istediği uzunluğu (50 token) öğrendi. Kursta "kayıp eğitim boyunca artar" denir; bizim çalıştırmada kayıp düştü, KL ise kurstaki gibi arttı (model başlangıç modelinden uzaklaştı). Kayıp eğrisinin yönü ayara bağlıdır (biz `beta = 0.04` kullandık); kursun asıl söylediği "kayba değil ödüle bakın" kısmı bizde de geçerli. v1'deki ilk denemeyle (43,2 → 9,5) karşılaştırınca bu çalıştırmada hata daha da düştü ve sınıra takılan örnek kalmadı.

Dosyalar: `12-5/` (`egitim_grafikleri.png`: ödül/kayıp/KL/uzunluk grafikleri, `once_sonra.png`, `egitim_gunlugu.json`, `once.json`, `sonra.json`, `kedi_uretimi.json`). LoRA ağırlıkları (24 MB) zip içinde kaldı, buraya kopyalanmadı.

## 12.6 — kurs kodu, Unsloth + GRPO (Gemma 3 1B, 250 adım, 63 dakika)

| Ölçüm | Başlangıç | Son |
|---|---:|---:|
| Toplam ödül (ilk/son 25 adım ort.) | 0,21 | 1,46 |
| `strict_format_reward_func` | 0,00 | 0,50 (en yüksek) |
| `xmlcount_reward_func` | −0,04 | 0,50 (en yüksek) |
| `int_reward_func` | 0,10 | 0,39 |
| `correctness_reward_func` | 0,15 | 0,07 |
| `soft_format_reward_func` | 0 | 0 (250 adımın hiçbirinde) |
| Ortalama cevap uzunluğu | 348 token | 62 token |
| Test kümesi (20 soru), katı format | %0 | %90 |
| Test kümesi (20 soru), doğru cevap | %5 (1/20) | %0 (0/20) |

**Yorum:** Model istenen formatı öğrendi (etiketler, sondaki satır sonu, tam sayı cevap). Doğruluk ise artmadı, düştü: format ödülleri (toplam 1,5) kolay, doğruluk ödülü (2) nadir geldiği için model akıl yürütmeyi 348'den 62 token'a kısaltarak formattan puan toplamayı öğrendi. Bu, Red Team bölümündeki "model ödül fonksiyonunun ödüllendirdiğini öğrenir" (reward hacking) bulgusunun gerçek eğitimdeki karşılığıdır. `soft_format_reward_func` hiç çalışmadı: kurs kodundaki `.` yeni satırı yakalamıyor (Red Team Test 2). KL 0'dır, çünkü Unsloth'un varsayılanı `beta = 0`.

Aynı 20 soruda "sayı olarak doğru" cevap ($, virgül, birim temizlenince) 4/20 → 0/20; bu 20 sorudaki ortalama toplam ödül 0,31 → 1,22 (`red_team_testleri.py` Test 6). Sunumda ikisi birlikte verilir: birebir 1/20 → 0/20, sayı olarak 4/20 → 0/20.

Not: "Doğru cevap" birebir metin karşılaştırmasıdır; eğitim öncesinde "540 meters", "60%" gibi sayısı doğru ama birimli cevaplar yanlış sayılır.

### "Calculate pi." testi (kurs sayfasındaki test)

- **Eğitim sonrası:** kısa ve formata tam uygun: `<reasoning>` içinde pi'nin tanımı ve "yaklaşık 3.14159", `<answer>` içinde `3.14159`.
- **Eğitim öncesi (LoRA kapalı):** uzun akıl yürütme (Gregory, BBP, Leibniz yöntemleri), cevap bozuk: `3.  14159`.

Bu da yukarıdaki bulguyu doğruluyor: model formatı öğrendi, düşünme kısmı kısaldı.

### Kaydetme

- 16 bit birleştirilmiş model kaydedildi (`/content/model`).
- GGUF Q8_0 dosyası üretildi (`gemma-3-1b-it.Q8_0.gguf`, llama.cpp / Ollama ile kullanılabilir). Dosyalar Colab oturumunda kaldı, buraya alınmadı (≈ 1 GB).

Bütün hücre çıktıları: `12-6/12_6_unsloth_grpo_kurs_colab_calistirilmis.ipynb`.

Dosyalar: `12-6/` (eğitim günlüğü, grafik, 20 sorunun önce/sonra cevapları).

## 12.6 (B) — düzeltilmiş ödüllerle ikinci deneme (14 Aralık 2026)

Dosyalar: `sonuclar/12-6b/`. 500/500 adım, 55 dakika (T4). Ödüller: sayısal doğruluk 3, format (DOTALL, ≥15 kelime) 0,5, int 0,25, xmlcount 0,5.

| 50 test sorusu | Önce | Sonra |
|---|---|---|
| Sayı olarak doğru | 14/50 | 2/50 |
| Birebir doğru (kurs ölçüsü) | 7/50 | 0/50 |
| Format | 29/50 | 47/50 |
| Düşünmede en az 1 işlem | 37/50 | 6/50 |
| Ortalama uzunluk | 263 token | 87 token |

Eğitim günlüğü (50 adımlık ortalamalar): doğruluk ödülü 0,41 → 100. adımdan sonra 0,05–0,16; format ve xmlcount 100. adımda tavana (0,5) ulaştı. Yorum: model yine bedava puanları (format + int + xmlcount = 1,25) seçti ve **hesap yapmayı bıraktı** ("needs to calculate…" deyip tahmin). Ödüldeki açıkları kapatmak yetmedi; ikinci bir ödül hackleme örneği. Üçüncü deneme `12_6c_hesap_odulu_colab.ipynb`: bedava puanlar kaldırıldı, format puanı yalnızca düşünmede en az 2 işlem varsa veriliyor.

## 12.5 (B) — tekrar cezası + içerik ödülü (14 Aralık 2026)

Dosyalar: `sonuclar/12-5b/`. 400/400 adım, 97 dakika (T4). Ödüller: kursun uzunluk ödülü (token) + tekrar cezası + insan özetiyle kelime örtüşmesi (bizim eklememiz).

| 10 doğrulama örneği | Önce | 12.5 (B) sonra | Karşılaştırma: 12.5 ilk çalışma (1.000 adım, yalnız kurs ödülü) |
|---|---|---|---|
| 50 token'a ortalama uzaklık | 43,2 | 21,0 | 4,9 |
| Ortalama tekrar oranı (3 kelimelik dizi) | %50 | %14 | %6 |
| Tekrar eden cümle | 33/62 | 3/28 | 0/24 |
| İnsan özetiyle örtüşme (F1) | 0,13 | 0,20 | — |

2 örnek (1 ve 2) hâlâ döngüde kalıp 96 token sınırına çarpıyor. Yorum: ek ödüller doğru yönde çalıştı (tekrar azaldı, örtüşme arttı) ama 400 adım, ilk çalışmanın 1.000 adımına yetişmedi. Sunum için ilk çalışma daha güçlü: eğitim sonrası hiç tekrar eden cümle yok.

## 12.6 son sürüm (Qwen2.5-1.5B-Instruct, 14 Aralık 2026)

Dosyalar: `sonuclar/12-6-son/`. 300/300 adım, 67 dakika. KL artık çalışıyor (0 → 0,007), uzunluk çökmedi (≈ 250 token), kesilme %3–5. Eğitimdeki doğruluk ödülü 0,61 → 0,70.

Ama model **hiç** `<reasoning>`/`<answer>` etiketi kullanmadı (format ödülü 300 adımda hep 0). Güvenlik ağı yalnızca "etiketli doğru"ya baktığı için bütün kontrol noktaları 0/60'ta berabere kaldı ve adım 0 (eğitim öncesi) seçildi; test sonuçları bu yüzden önce = sonra (herhangi doğru 56/100).

Doğrulama kümesinde etiketten bağımsız doğruluk: adım 0: 39/60, 50: 40, 100: 39, 150: 43, 200: 43, **250: 44**, 300: 43.

Sonraki adımlar: `12_6_son_degerlendirme_colab.ipynb` (eğitimsiz, ≈ 20–25 dk) Drive'daki kontrol noktalarını düzeltilmiş seçimle 100 test sorusunda ölçer. `12_6_son_guvenli_grpo_colab.ipynb` 2. sürüm: istemde örnek + etiket ödülü + düzeltilmiş seçim.

## 12.6 son sürüm, düzeltilmiş seçim (14 Aralık 2026)

`12_6_son_degerlendirme_colab.ipynb` (eğitimsiz) Drive'daki kontrol noktalarını (etiketli, herhangi) sırasıyla yeniden seçti: **adım 250** (doğrulama 39 → 44/60). 100 GSM8K test sorusunda (seçimde kullanılmadı) sayı olarak doğru **56 → 63** (13 kazanıldı, 6 kaybedildi); etiketli 0 → 0, ortalama uzunluk 261 → 259 token. Dosyalar: `sonuclar/12-6-son-degerlendirme/`. LoRA ağırlıkları boyut nedeniyle depoya eklenmedi.
