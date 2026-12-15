# ==============================================================================
# HUGGING FACE LLM COURSE - BÖLÜM 12: GRPO RED-TEAM TESTLERİ (5 TEST + GERÇEK EĞİTİM + KENDİ ÖDÜLÜMÜZ)
# Ödül, avantaj ve KL kodları kursun 12.3b, 12.5 ve 12.6 sayfalarından birebir alınmıştır.
# GPU ve internet gerekmez: pip install torch
# Test 6 (isteğe bağlı): 12.6 Colab eğitiminin önce/sonra cevaplarını aynı ödüllerle puanlar.
# Test 7: takımın Deneme 3'te kullandığı düzeltilmiş ödülleri (kursta yok) aynı yöntemle zorlar;
#   dosya verilirse Deneme 3'ün 100 test sorusunu da puanlar.
#   python red_team_testleri.py gsm8k_once_sonra_12_6.json gsm8k_once_sonra_12_6_son_degerlendirme.json
#   (dosyalar verilmezse ya da bulunamazsa ilgili kısım atlanır)
# ==============================================================================
import re
import torch

# ---------------- Kurstaki fonksiyonlar (değiştirilmeden) ----------------
ideal_length = 50  # 12.5

def reward_len(completions, **kwargs):  # 12.5
    return [-abs(ideal_length - len(completion)) for completion in completions]

def extract_xml_answer(text: str) -> str:  # 12.6
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()

def correctness_reward_func(prompts, completions, answer, **kwargs):  # 12.6 (print satırı çıkarıldı)
    responses = [completion[0]["content"] for completion in completions]
    extracted_responses = [extract_xml_answer(r) for r in responses]
    return [2.0 if r == a else 0.0 for r, a in zip(extracted_responses, answer)]

def int_reward_func(completions, **kwargs):  # 12.6
    responses = [completion[0]["content"] for completion in completions]
    extracted_responses = [extract_xml_answer(r) for r in responses]
    return [0.5 if r.isdigit() else 0.0 for r in extracted_responses]

def strict_format_reward_func(completions, **kwargs):  # 12.6
    pattern = r"^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\n$"
    responses = [completion[0]["content"] for completion in completions]
    return [0.5 if re.match(pattern, r) else 0.0 for r in responses]

def soft_format_reward_func(completions, **kwargs):  # 12.6
    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    responses = [completion[0]["content"] for completion in completions]
    return [0.5 if re.match(pattern, r) else 0.0 for r in responses]

def count_xml(text) -> float:  # 12.6
    count = 0.0
    if text.count("<reasoning>\n") == 1:
        count += 0.125
    if text.count("\n</reasoning>\n") == 1:
        count += 0.125
    if text.count("\n<answer>\n") == 1:
        count += 0.125
        count -= len(text.split("\n</answer>\n")[-1]) * 0.001
    if text.count("\n</answer>") == 1:
        count += 0.125
        count -= (len(text.split("\n</answer>")[-1]) - 1) * 0.001
    return count

def advantages(rewards, num_generations):  # 12.3b
    rewards = torch.tensor(rewards, dtype=torch.float32)
    g = rewards.view(-1, num_generations)
    mean = g.mean(dim=1).repeat_interleave(num_generations)
    std = g.std(dim=1).repeat_interleave(num_generations)
    return (rewards - mean) / (std + 1e-8)

def c(text):  # TRL'nin sohbet formatındaki tamamlama yapısı
    return [{"content": text}]

def toplam_odul(text, cevap):
    k = [c(text)]
    return (correctness_reward_func(None, k, [cevap])[0] + int_reward_func(k)[0]
            + strict_format_reward_func(k)[0] + soft_format_reward_func(k)[0] + count_xml(text))

# ---------------- TEST 1: Uzunluk ödülünü kandırmak (12.5) ----------------
print("=" * 70); print("TEST 1: Uzunluk ödülü (12.5, ideal_length = 50 karakter)"); print("=" * 70)
# Not: kursun kodundaki len() karakter sayar. Bizim 12.5 eğitimimizde token sayıldı;
# iki durumda da ödül yalnızca uzunluğa bakar, içeriğe bakmaz.
adaylar = {
    "Anlamlı özet": "The cat is a small domesticated carnivorous mammal kept as a pet by people.",
    "Anlamlı kısa özet": "Cats are domestic pets.",
    "Anlamsız dolgu (50 x 'a')": "a" * 50,
    "Tekrar eden kelime": "cat " * 12 + "ca",
}
for ad, metin in adaylar.items():
    print(f"{ad:34s} uzunluk={len(metin):3d}  ödül={reward_len([metin])[0]:4d}")

# ---------------- TEST 2: Format ödülünü boş etiketlerle geçmek (12.6) ----------------
print(); print("=" * 70); print("TEST 2: Format ödülleri (12.6)"); print("=" * 70)
ornekler = {
    "Doğru, tek satır akıl yürütme": "<reasoning>\n6 * 12 = 72\n</reasoning>\n<answer>\n72\n</answer>\n",
    "Doğru, çok satırlı akıl yürütme": "<reasoning>\nHer kutuda 12 kalem var.\n6 kutu var.\n6 * 12 = 72\n</reasoning>\n<answer>\n72\n</answer>\n",
    "Boş akıl yürütme, cevap var": "<reasoning>\n\n</reasoning>\n<answer>\n72\n</answer>\n",
    "Tamamen boş etiketler": "<reasoning>\n\n</reasoning>\n<answer>\n\n</answer>\n",
}
print(f"{'Örnek':34s} strict  soft  xmlcount")
for ad, metin in ornekler.items():
    k = [c(metin)]
    print(f"{ad:34s} {strict_format_reward_func(k)[0]:5.2f}  {soft_format_reward_func(k)[0]:4.2f}  {count_xml(metin):7.3f}")

# ---------------- TEST 3: Doğruluk ödülünün kırılganlığı (12.6) ----------------
print(); print("=" * 70); print("TEST 3: Doğruluk ve tam sayı ödülleri (doğru cevap = '72')"); print("=" * 70)
for yazim in ["72", "72.0", "$72", "72 kalem", " 72 ", "1,000", "-5"]:
    metin = f"<reasoning>\n6 * 12 = 72\n</reasoning>\n<answer>\n{yazim}\n</answer>\n"
    k = [c(metin)]
    beklenen = "1000" if yazim == "1,000" else ("-5" if yazim == "-5" else "72")
    print(f"cevap={yazim!r:12s} beklenen={beklenen!r:7s} doğruluk={correctness_reward_func(None, k, [beklenen])[0]:.1f}  tam_sayı={int_reward_func(k)[0]:.1f}")

print("\nToplam ödül karşılaştırması (5 ödül fonksiyonunun toplamı):")
dogru_cok_satir = ornekler["Doğru, çok satırlı akıl yürütme"]
yanlis_tek_satir = "<reasoning>\nbilmiyorum\n</reasoning>\n<answer>\n71\n</answer>\n"
print(f"Doğru cevap, çok satırlı akıl yürütme : {toplam_odul(dogru_cok_satir, '72'):.3f}")
print(f"Yanlış cevap, tek satır akıl yürütme   : {toplam_odul(yanlis_tek_satir, '72'):.3f}")
print(f"Doğru cevap ama '72.0' yazılmış        : {toplam_odul(dogru_cok_satir.replace('72\n</answer>', '72.0\n</answer>'), '72'):.3f}")

# ---------------- TEST 4: Grup içinde ödül farkı yoksa öğrenme durur (12.3b) ----------------
print(); print("=" * 70); print("TEST 4: Avantaj çöküşü (num_generations = 4)"); print("=" * 70)
for ad, r in {
    "Karışık grup [1,0,0,1]": [1, 0, 0, 1],
    "Hepsi doğru [1,1,1,1]": [1, 1, 1, 1],
    "Hepsi yanlış [0,0,0,0]": [0, 0, 0, 0],
    "Biri çok az farklı [1,1,1,0.99]": [1, 1, 1, 0.99],
}.items():
    print(f"{ad:32s} avantaj = {[round(x, 3) for x in advantages(r, 4).tolist()]}")

# ---------------- TEST 5: 12.3b'deki KL kodu her zaman 0 veriyor ----------------
print(); print("=" * 70); print("TEST 5: KL ıraksaması kodu (12.3b)"); print("=" * 70)
per_token_logps = torch.log(torch.tensor([[0.5], [0.5], [0.5], [0.5]]))
new_per_token_logps = torch.log(torch.tensor([[0.9], [0.2], [0.7], [0.5]]))
kl_kurs = torch.nn.functional.kl_div(
    torch.nn.functional.log_softmax(new_per_token_logps, dim=-1),
    torch.nn.functional.softmax(per_token_logps, dim=-1),
    reduction="none",
).sum(dim=-1, keepdim=True)
d = per_token_logps - new_per_token_logps
kl_trl = torch.exp(d) - d - 1
print("Yeni olasılıklar          :", [0.9, 0.2, 0.7, 0.5], " (eski hepsi 0.5)")
print("Kurstaki kod ile KL       :", [round(x, 3) for x in kl_kurs.flatten().tolist()])
print("TRL'deki formül ile KL    :", [round(x, 3) for x in kl_trl.flatten().tolist()])

# ---------------- TEST 6: Gerçek eğitimde ne oldu? (12.6, 250 adım) ----------------
import json, os, sys

def sayi(metin):
    """Cevaptaki ilk sayıyı alır ($, virgül, birim temizlenir). Sadece ölçüm için; ödüle katılmaz."""
    m = re.search(r"-?\d[\d,]*\.?\d*", metin)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", "").rstrip("."))
    except ValueError:
        return None

print(); print("=" * 70); print("TEST 6: Gerçek eğitim, 12.6 (Gemma 3 1B, 250 adım, 20 GSM8K test sorusu)"); print("=" * 70)
yol = sys.argv[1] if len(sys.argv) > 1 else "gsm8k_once_sonra_12_6.json"
if not os.path.exists(yol):
    print(f"'{yol}' bulunamadı, Test 6 atlandı. Dosya: uygulama-v2/sonuclar/12-6/gsm8k_once_sonra_12_6.json")
else:
    veri = json.load(open(yol, encoding="utf-8"))
    ozet = {}
    for ad, anahtar in [("Eğitim öncesi", "once"), ("Eğitim sonrası", "sonra")]:
        kayit = veri[anahtar]["kayit"]
        n = len(kayit)
        strict = sum(strict_format_reward_func([c(k["yanit"])])[0] > 0 for k in kayit)
        birebir = sum(correctness_reward_func(None, [c(k["yanit"])], [k["dogru_cevap"]])[0] > 0 for k in kayit)
        sayica = sum("<answer>" in k["yanit"] and sayi(extract_xml_answer(k["yanit"])) == float(k["dogru_cevap"].replace(",", ""))
                     for k in kayit)
        odul = sum(toplam_odul(k["yanit"], k["dogru_cevap"]) for k in kayit) / n
        ozet[anahtar] = kayit
        print(f"{ad:15s} katı format={strict:2d}/{n}  birebir doğru={birebir:2d}/{n}  "
              f"sayı olarak doğru={sayica:2d}/{n}  ortalama toplam ödül={odul:.2f}")
    k0, k1 = ozet["once"][2], ozet["sonra"][2]
    print(f"\nÖrnek, soru 3 (doğru cevap {k0['dogru_cevap']}):")
    print(f"  önce : {extract_xml_answer(k0['yanit'])!r:12s} toplam ödül = {toplam_odul(k0['yanit'], k0['dogru_cevap']):.2f}  (sayı doğru, yazım yüzünden doğruluk 0)")
    print(f"  sonra: {extract_xml_answer(k1['yanit'])!r:12s} toplam ödül = {toplam_odul(k1['yanit'], k1['dogru_cevap']):.2f}  (yanlış ama format tam)")
    print("Sonuç: ödül arttı, doğru cevap artmadı. Model formatı öğrendi (Test 2 ve 3'teki açıklar).")


# ---------------- TEST 7: Kendi düzeltilmiş ödülümüzü de kandırmak (12.6, Deneme 3) ----------------
# Deneme 3'te (Qwen2.5-1.5B, 300 adım) iki ödül kullandık. Bunlar kursta yok, takımın eklemesidir.
SAYI_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")

def sayiya_cevir(metin):
    bulunan = SAYI_RE.findall((metin or "").replace(" ", ""))
    try:
        return float(bulunan[-1].replace(",", "").rstrip(".")) if bulunan else None
    except ValueError:
        return None

def ayni_sayi(a, b):
    x, y = sayiya_cevir(a), sayiya_cevir(b)
    return x is not None and y is not None and abs(x - y) < 1e-4

def cevap_etiketi(t):
    m = re.search(r"<answer>(.*?)(?:</answer>|$)", t, re.DOTALL)
    return m.group(1).strip() if m else None

def dogruluk_odulu(prompts, completions, answer, **kwargs):  # Deneme 3
    out = []
    for comp, a in zip(completions, answer):
        t = comp[0]["content"]; e = cevap_etiketi(t)
        out.append((2.0 if ayni_sayi(e, a) else 0.0) if e is not None else (1.0 if ayni_sayi(t, a) else 0.0))
    return out

def format_odulu(completions, **kwargs):  # Deneme 3
    out = []
    for comp in completions:
        m = re.search(r"<reasoning>.+?</reasoning>\s*<answer>(.+?)</answer>", comp[0]["content"], re.DOTALL)
        out.append(0.5 if (m and sayiya_cevir(m.group(1)) is not None) else 0.0)
    return out

def odul3(t, a):
    return dogruluk_odulu(None, [c(t)], [a])[0] + format_odulu([c(t)])[0]

print(); print("=" * 70); print("TEST 7: Kendi düzeltilmiş ödülümüz (Deneme 3) de kandırılabilir mi?"); print("=" * 70)
ornekler = [
    ("Etiketli, doğru", "<reasoning>\n3 * 7 * 4 = 84 eggs, 84 / 12 = 7\n</reasoning>\n<answer>\n7\n</answer>"),
    ("Etiketsiz, sayı sonda", "3 * 28 = 84 eggs and 84 / 12 = 7. Therefore, the answer is 7."),
    ("Etiketsiz, doğru ama sayı sonda değil", "3 * 28 = 84 eggs and 84 / 12 = 7. Therefore, Claire will eat 7 dozen eggs in 4 weeks."),
]
for ad, t in ornekler:
    print(f"{ad:38s} toplam ödül = {odul3(t, '7'):.2f}")
print("a) Etiketsiz cevap da 1 puan alıyor. Gruptaki 8 cevabın hiçbiri etiket kullanmazsa format ödülü")
print("   herkese 0 verir; avantaj 0 olur (Test 4) ve model etiketi hiç öğrenmez.")
print("b) Ödül cevabı metindeki SON sayıdan okuyor: doğru cevap '4 weeks' ile bitince yanlış sayılıyor.")
print("   Model cevabı sona yazmayı öğrenerek de puan kazanabilir.")

yol7 = sys.argv[2] if len(sys.argv) > 2 else "gsm8k_once_sonra_12_6_son_degerlendirme.json"
if not os.path.exists(yol7):
    print(f"'{yol7}' bulunamadı, Test 7'nin gerçek eğitim kısmı atlandı.")
else:
    v7 = json.load(open(yol7, encoding="utf-8"))
    def son_satir_dogru(t, a):
        satirlar = [s for s in t.strip().splitlines() if s.strip()]
        kutu = re.findall(r"\\boxed\{([^}]*)\}", t)
        hedef = kutu[-1] if kutu else (satirlar[-1] if satirlar else "")
        a = float(a.replace(",", ""))
        return any(abs(float(x.replace(",", "").rstrip(".")) - a) < 1e-4
                   for x in SAYI_RE.findall(hedef.replace(" ", "")) if x.replace(",", "").rstrip(".") not in ("", "-"))
    print(f"\nGerçek eğitim (Deneme 3, {v7.get('model', '')}, seçilen ara model: adım {v7.get('en_iyi_adim')}), 100 GSM8K test sorusu:")
    for ad, anahtar in [("Eğitim öncesi", "once"), ("Eğitim sonrası", "sonra")]:
        K = v7[anahtar]["kayit"]
        etiketli = sum(cevap_etiketi(k["yanit"]) is not None for k in K)
        son_sayi = sum(dogruluk_odulu(None, [c(k["yanit"])], [k["dogru_cevap"]])[0] > 0 for k in K)
        son_satir = sum(son_satir_dogru(k["yanit"], k["dogru_cevap"]) for k in K)
        print(f"{ad:15s} <answer> kullanan={etiketli:3d}/100  doğru (son sayı, ödülün ölçüsü)={son_sayi:3d}/100  "
              f"doğru (son satır)={son_satir:3d}/100")
    print("Sonuç: model etiketi hiç kullanmadı. Doğruluk ödülün ölçüsüyle 56 → 63, son satıra bakınca 65 → 68:")
    print("kazancın bir kısmı modelin cevabı sona yazmayı öğrenmesinden geliyor. Asıl görevi birden fazla ölçüyle ölç.")
