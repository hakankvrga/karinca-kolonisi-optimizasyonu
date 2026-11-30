# 🐜 Karınca Kolonisi Optimizasyonu (ACO) — Step-by-Step Demo ve `berlin52` Benchmark Projesi

**Ders:** Zeki Optimizasyon Yöntemleri (Yazılım Mühendisliği Yüksek Lisans)  
**Konu:** Karınca Kolonisi Algoritması (Ant Colony Optimization - ACO): Sezgisel İşleyişi, Lokal Minimumdan Kaçış, Global Optimuma Yakınsama ve TSPLIB `berlin52` Benchmark Analizi

---

## 📌 Proje Özeti

Bu çalışma, Gezgin Satıcı Problemi (TSP) üzerinde **Karınca Kolonisi Optimizasyonu (ACO)** algoritmasının karar mekanizmasını, feromon buharlaşması ($\rho$) ile lokal minimum tuzaklarından kaçışını ve pozitif geri besleme ile global minimuma yakınsamasını hem adım adım görsel bir demo hem de literatürdeki standart **`berlin52`** veri seti üzerinde incelemektedir.

### 📁 Klasör ve Dosya Yapısı

| Dosya / Klasör | Açıklama |
| :--- | :--- |
| [`01_step_by_step_demo.ipynb`](01_step_by_step_demo.ipynb) | **Canlı Sunum Demosu:** 5 şehirlik mikro örnekte tek bir karıncanın adım adım olasılıksal yol seçimi (Bölüm A) ve 25 şehirlik haritada İterasyon 1, 10, 30, 100 feromon izi evrimi (Bölüm B). |
| [`02_benchmark.py`](02_benchmark.py) | **Benchmark Motoru:** Gömülü TSPLIB `berlin52` veri seti üzerinde En Yakın Komşu (Nearest Neighbor) ve farklı buharlaşma oranlarına ($\rho \in \{0.1, 0.5, 0.9\}$) sahip ACO algoritmalarını 10 farklı `seed` ile karşılaştıran modüler Python kodu. |
| [`02_benchmark_analiz.ipynb`](02_benchmark_analiz.ipynb) | **Benchmark Analiz Defteri:** Üretilen istatistiksel tabloların ve 300 DPI grafiklerin karşılaştırmalı yorumları. |
| [`Karınca Kolonisi Optimizasyonu (ACO).pptx`](Karınca%20Kolonisi%20Optimizasyonu%20(ACO).pptx) | **PowerPoint Sunumu:** Tüm grafik ve tabloları içeren 16:9 geniş ekran sunum dosyası. |
| [`outputs/`](outputs/) | **Çıktılar:** Benchmark özet/detaylı CSV tabloları ve 300 DPI yüksek çözünürlüklü PNG grafikleri. |
| [`requirements.txt`](requirements.txt) | Gerekli Python kütüphaneleri (`numpy`, `pandas`, `matplotlib`, `seaborn`, `jupyter`). |

---

## 📊 `berlin52` Benchmark Sonuçları (Bilinen Global Optimum: `7542`)

Her algoritma konfigürasyonu **10 farklı rastgele tohum (`seed`)** ile çalıştırılmıştır ([`outputs/benchmark_ozet_tablo.csv`](outputs/benchmark_ozet_tablo.csv)):

| Yöntem | Buharlaşma ($\rho$) | En İyi Mesafe | Ortalama Mesafe | Standart Sapma | En İyi Sapma (% Gap) | Ortalama Sapma (% Gap) | Ortalama Süre (sn) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **En Yakın Komşu (Nearest Neighbor)** | - | 8206.0 *(Şehir 0: 8980)* | 9328.5 | 494.9 | %8.80 *(%19.07)* | %23.69 | 0.0002 |
| **ACO (Düşük Buharlaşma)** | `0.1` | **7547.0** | 7665.4 | 77.1 | **%0.07** | %1.64 | 5.914 |
| **ACO (Dengeli Buharlaşma)** | **`0.5`** | **7547.0** | **7642.3** | 50.4 | **%0.07** | **%1.33** | 5.784 |
| **ACO (Yüksek Buharlaşma)** | `0.9` | 7574.0 | 7650.6 | 28.7 | %0.42 | %1.44 | 5.815 |

---

## 🖼️ Üretilen Görseller (`outputs/`)

### 1. `berlin52` Rota Karşılaştırması (En Yakın Komşu vs. ACO)
![berlin52 Rota Karşılaştırması](outputs/03_berlin52_rota_karsilastirma.png)

### 2. Yakınsama Eğrisi (İterasyon vs. Toplam Tur Mesafesi)
![Yakınsama Eğrisi](outputs/01_yakinsama_egrisi.png)

### 3. Feromon Buharlaşma Oranının ($\rho$) Çözüm Kalitesine Etkisi
![Buharlaşma Oranı Etkisi](outputs/02_buharlasma_orani_etkisi.png)

### 4. İterasyonlar Boyunca Feromon Yoğunluğu Evrimi (İterasyon 1, 10, 30, 100)
![Feromon Evrimi](outputs/04_iterasyon_feromon_gelisimi.png)

### 5. `berlin52` Tüm Olası Yollar Ağı (1.326 Bağlantı) ve Global Optimum (`7542`)
![berlin52 Tüm Yollar ve Optimum](outputs/05_berlin52_tum_yollar_karsilastirma.png)

---

## 🚀 Kurulum ve Çalıştırma

```bash
# 1. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 2. Benchmark testlerini ve grafikleri yeniden üretmek için
python 02_benchmark.py

# 3. Jupyter Notebook demolarını açmak için
jupyter notebook 01_step_by_step_demo.ipynb
```
