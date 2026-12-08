# Lightweight TCN IDS

**DDoS saldırılarının erken evrede tespiti için paket penceresi tabanlı hafif derin öğrenme modeli**

> Akademik araştırma prototipi — otomatik trafik engelleme yapmaz. Gerçek ağ ortamında güvenilir genelleme henüz doğrulanmamıştır.

Google Colab üzerinde eğitilen nedensel Temporal Convolutional Network (TCN), iki veya dört paketlik akış başlangıçlarını sınıflandırır. Birincil W2 modelinin ONNX sürümü Kali Linux üzerinde CPU ile doğrulanmış ve pasif paket yakalama prototipine entegre edilmiştir.

## Mimari

![TCN mimarisi](docs/figures/architecture.png)

- 4 giriş özelliği: paket uzunluğu, payload uzunluğu, TTL ve paketler arası süre (IAT).
- W2 model girdi biçimi: `(N, 4, 2)`, float32. IAT saniye cinsinden alınır, `log1p(IAT × 10⁶)` dönüşümü uygulanır; standardizasyon parametreleri sadece eğitim kümesinden elde edilmiştir.
- 1.153 eğitilebilir parametre; ONNX dosyası 11.932 bayt. W2 karar eşiği 0,25; W4 karşılaştırma eşiği 0,70.
- Bağlantı kimlikleri model girdisi değildir. Canlı akış gruplaması kaynak veri setinin çevrimdışı yöntemine birebir eşdeğer değildir.

## Sonuçlar

| Metrik | W2 | W4 |
|---|---:|---:|
| Test penceresi | 285.008 | 98.862 |
| Accuracy | %99,9397 | %86,6875 |
| Balanced Accuracy | %99,3359 | %92,3347 |
| Macro F1 | %99,6462 | %78,8700 |
| Saldırı duyarlılığı | %99,9993 | %84,7163 |
| Yanlış alarm oranı | %1,3274 | %0,0469 |
| ROC-AUC | 0,996244 | 0,927369 |

Bu değerler aynı kaynak veri setindeki ayrı zaman dilimleri ve bağlantı grupları ile oluşturulmuş test kümelerine aittir; harici veri seti performansı değildir. W2 ve W4 eğitim örnekleri ve normalizasyonları farklıdır; karşılaştırma yalnızca pencere boyutunun nedensel etkisini ölçmez.

![Hata matrisleri](docs/figures/cm.png)

![Eğitim geçmişi](docs/figures/training.png)

![ROC ve PR eğrileri](docs/figures/roc.png)

### Kali Linux doğrulaması

- 285.008 test penceresinde Colab ve Kali sınıf tahminleri %100 eşleşmiştir.
- 5.000 tekli ölçümde ortalama normalizasyon + çıkarım + karar süresi 0,044254 ms; P95 0,063967 ms.
- Batch 4096 ile medyan yaklaşık 606.395 pencere/saniye (kayıtlı özellik matrisleri; canlı ağ kapasitesi değildir).
- Pasif canlı oturumda 84 paket, 9 pencere, 0,413383 ms ortalama işlem süresi. Canlı oturumun tüm pencereleri için gerçek etiket mevcut değildir.
- Kontrollü 10 HTTPS ve 10 DNS işleminde 20/20 yanlış alarm. IAT ve TTL duyarlılığı ve veri/ortam farkları önemli sınırlamalardır. Bu nedenle prototip operasyonel güvenlik sistemi olarak önerilmez.

![Kali performans ölçümleri](docs/figures/perf.png)

## Dosya yapısı

```text
Lightweight-TCN-IDS/
├── README.md
├── .gitignore
├── notebooks/     # Çıktıları temizlenmiş özgün Colab kodu
├── kali/          # ONNX, scaler, yapılandırma, Python modülleri
├── results/       # Seçilmiş toplu deney sonuçları
└── docs/          # Türkçe akademik rapor ve şekiller
```

## Kali Linux üzerinde kullanım

Python 3.14.10 ve ONNX Runtime 1.32.0 ile kaydedilmiş deney ortamı. Aşağıdaki komutlar Linux üzerinde çalıştırılır; ağ arayüzü adını kendi sisteminize göre seçin.

```bash
cd kali
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r kali_requirements_frozen.txt
python -c "from tcn_inference import TCNInference, run_unit_tests; run_unit_tests(TCNInference())"
```

Tam test ve performans doğrulaması için kişisel orijinal `Kali_TCN_IDS_FINAL.zip` arşivinden `w2_test_raw.npz` ve `w2_reference_predictions.npz` dosyalarını `kali/` klasörüne yerleştirin. `package_manifest.json` özgün dağıtım dosyalarının SHA256 değerlerini içerir. Ardından:

```bash
python verify_kali.py
python final_kali_benchmark.py
```

Kendi yetkili ağ ortamında, yalnızca pasif izleme amacıyla deneysel prototip:

```bash
sudo .venv/bin/python live_ids.py --interface eth0 --duration 60
```

Oturum kayıtları `kali/ids_logs/` altında oluşur. Kontrollü deney betiklerindeki IP ve arayüz ayarları orijinal laboratuvar ortamına aittir. Bazı analiz betikleri özgün arşivdeki `flow_window_report.json` gibi ayrıntılı deney kayıtlarını gerektirir; bunlar bu depoya dahil edilmemiştir. `results/kali/` altındaki bazı JSON dosyaları paylaşım için bireysel kayıtları çıkarılmış özetlerdir; orijinal betik girdilerinin yerini tutmaz.

## Veri seti ve tekrar üretilebilirlik

- Kaynak: [FlowTrace-IDB](https://github.com/gongwolf/FlowTrace-IDB), CICDDoS2019 türevi veri.
- Orijinal veri: [CIC-DDoS2019 — Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ddos-2019.html).
- Colab notebook kod hücreleri korunmuştur; çıktı ve yürütme metadata'sı temizlenmiştir. Notebook orijinal PKL dosyalarını ve Colab/Drive dizin yapısını gerektirir. Güvenilmeyen pickle dosyalarını çalıştırmayın.
- Ham veri, akış manifestleri, tekil tahminler, kişisel sistem bilgileri ve orijinal deney arşivleri bu pakete dahil değildir. CICDDoS2019 kaynak verisinin kullanımı ve yeniden dağıtımı, veri setine ve ilgili yayına atıf yapılması koşuluyla izinlidir; [veri seti kullanım koşulları](https://www.unb.ca/cic/datasets/ddos-2019.html). FlowTrace-IDB kodunun lisansı MIT olup kaynak veri setlerinin kendi koşulları geçerlidir. Bu depo ham veri içermemektedir. Kamuya açık görüntüleme, bu projenin özgün kodu için ayrıca bir açık kaynak lisansı verildiği anlamına gelmez.

## Kaynakça

- I. Sharafaldin, A. H. Lashkari, S. Hakak ve A. A. Ghorbani, *Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy*, IEEE ICCST, 2019. [DOI: 10.1109/CCST.2019.8888419](https://doi.org/10.1109/CCST.2019.8888419).
- University of New Brunswick, Canadian Institute for Cybersecurity, [CICDDoS2019 veri seti](https://www.unb.ca/cic/datasets/ddos-2019.html).
- [FlowTrace-IDB proje deposu](https://github.com/gongwolf/FlowTrace-IDB).
- S. Bai, J. Z. Kolter ve V. Koltun, *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*, 2018. [arXiv:1803.01271](https://arxiv.org/abs/1803.01271).

## Akademik rapor

[Türkçe nihai rapor (Word)](docs/DDoS_TCN_Nihai_Akademik_Rapor.docx)

Geliştiren: Naife Turgut — Bilgisayar Mühendisliği.
