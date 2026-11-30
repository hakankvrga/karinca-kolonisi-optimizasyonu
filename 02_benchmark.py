# -*- coding: utf-8 -*-
"""
02_benchmark.py
================
Karınca Kolonisi Optimizasyonu (ACO) - TSPLIB berlin52 Benchmark ve Parametre Analizi

Bu betik:
1. Literatürde global optimumu bilinen 'berlin52' (52 şehir, Optimum = 7542) veri setini koda gömülü içerir.
2. Açgözlü 'En Yakın Komşu (Nearest Neighbor)' algoritması ile ACO algoritmasını karşılaştırır.
3. Buharlaşma oranının (rho in {0.1, 0.5, 0.9}) yakınsama ve çözüm kalitesine etkisini 10 farklı seed ile test eder.
4. Sonuçları 'outputs/' klasörüne CSV tablosu ve 300 DPI akademik/mat renk paletli grafikler olarak kaydeder.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Windows terminalinde UTF-8 karakterlerin (ρ, ± vb.) sorunsuz yazdırılması için
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Çıktı klasörünü oluştur
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. AKADEMİK / MAT RENK PALETİ VE GÖRSEL AYARLAR (300 DPI)
# ---------------------------------------------------------------------------
PALETTE = {
    "slate": "#2B3A42",       # Koyu Arduvaz (Ana metin ve vurgular)
    "teal": "#3B7A75",        # Muted Teal (Dengeli ACO / Ana başarılı seri)
    "terracotta": "#B85D43",  # Kiremit (En Yakın Komşu / Yüksek buharlaşma)
    "amber": "#C8963E",       # Mat Kehribar (Düşük buharlaşma)
    "grey": "#8D99AE",        # Yumuşak Gri (Yardımcı çizgiler / şehir noktaları)
    "light_bg": "#F8F9FA",    # Çok açık mat arka plan
    "grid": "#E2E6EA"         # Izgara çizgisi rengi
}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": PALETTE["grid"],
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "axes.facecolor": "#FFFFFF",
    "figure.facecolor": "#FFFFFF",
    "text.color": PALETTE["slate"],
    "axes.labelcolor": PALETTE["slate"],
    "xtick.color": PALETTE["slate"],
    "ytick.color": PALETTE["slate"],
})

# ---------------------------------------------------------------------------
# 2. GÖMÜLÜ TSPLIB BERLIN52 VERİ SETİ (52 Şehir, Global Optimum = 7542)
# ---------------------------------------------------------------------------
BERLIN52_COORDS = np.array([
    [565.0, 575.0], [25.0, 185.0], [345.0, 750.0], [945.0, 685.0],
    [845.0, 655.0], [880.0, 660.0], [25.0, 230.0], [525.0, 1000.0],
    [580.0, 1175.0], [650.0, 1130.0], [1605.0, 620.0], [1220.0, 580.0],
    [1465.0, 200.0], [1530.0, 5.0], [845.0, 680.0], [725.0, 370.0],
    [145.0, 665.0], [415.0, 635.0], [510.0, 875.0], [560.0, 365.0],
    [300.0, 465.0], [520.0, 585.0], [480.0, 415.0], [835.0, 625.0],
    [975.0, 580.0], [1215.0, 245.0], [1320.0, 315.0], [1250.0, 400.0],
    [660.0, 180.0], [410.0, 250.0], [420.0, 555.0], [575.0, 665.0],
    [1150.0, 1160.0], [700.0, 580.0], [685.0, 595.0], [685.0, 610.0],
    [770.0, 610.0], [795.0, 645.0], [720.0, 635.0], [760.0, 650.0],
    [475.0, 960.0], [95.0, 260.0], [875.0, 920.0], [700.0, 500.0],
    [555.0, 815.0], [830.0, 485.0], [1170.0, 65.0], [830.0, 610.0],
    [605.0, 625.0], [595.0, 360.0], [1340.0, 725.0], [1740.0, 245.0]
], dtype=np.float64)

BERLIN52_OPTIMUM = 7542.0


def compute_distance_matrix(coords: np.ndarray, tsplib_euc2d: bool = True) -> np.ndarray:
    """
    Şehir koordinatlarından simetrik mesafe matrisi üretir.
    TSPLIB EUC_2D standardında mesafeler en yakın tam sayıya yuvarlanır.
    """
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    if tsplib_euc2d:
        dist = np.floor(dist + 0.5)
    return dist


def calculate_tour_length(tour: np.ndarray, dist_matrix: np.ndarray) -> float:
    """Verilen bir şehir sıralamasının (turun) başlangıca dönüş dahil toplam uzunluğunu hesaplar."""
    return float(np.sum(dist_matrix[tour, np.roll(tour, -1)]))


# ---------------------------------------------------------------------------
# 3. EN YAKIN KOMŞU (NEAREST NEIGHBOR) ALGORİTMASI (Açgözlü / Greedy)
# ---------------------------------------------------------------------------
def nearest_neighbor_tsp(dist_matrix: np.ndarray, start_city: int = 0) -> tuple[np.ndarray, float]:
    """
    Sadece o anki en yakın şehre giden açgözlü (greedy) algoritma.
    İleriyi planlamadığı için kolayca lokal minimuma (yerel tuzağa) takılır.
    """
    n = dist_matrix.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour = np.zeros(n, dtype=int)

    current = start_city
    tour[0] = current
    visited[current] = True

    for step in range(1, n):
        dists = np.where(~visited, dist_matrix[current], np.inf)
        next_city = int(np.argmin(dists))
        tour[step] = next_city
        visited[next_city] = True
        current = next_city

    return tour, calculate_tour_length(tour, dist_matrix)


# ---------------------------------------------------------------------------
# 4. KARINCA KOLONİSİ OPTİMİZASYONU (ACO - Ant System / Elitist Destekli)
# ---------------------------------------------------------------------------
class AntColonyTSP:
    """
    Gezgin Satıcı Problemi (TSP) için Karınca Kolonisi Optimizasyonu.
    Sezgisel olarak iki bilgiyi birleştirir:
      1. Feromon (tau): Geçmiş karıncaların bıraktığı tecrübe izi.
      2. Sezgi / Görünürlük (eta = 1 / mesafe): Yakın şehrin cazibesi.
    """

    def __init__(
        self,
        dist_matrix: np.ndarray,
        n_ants: int = 52,
        n_iterations: int = 150,
        alpha: float = 1.0,
        beta: float = 4.0,
        rho: float = 0.5,
        q: float = 100.0,
        elitist_weight: float = 2.0,
        seed: int = 42,
    ):
        self.dist_matrix = dist_matrix
        self.n_cities = dist_matrix.shape[0]
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha                  # Feromon (tecrübe) önem ağırlığı
        self.beta = beta                    # Mesafe (sezgi) önem ağırlığı
        self.rho = rho                      # Buharlaşma oranı (0 ile 1 arası)
        self.q = q                          # Bırakılan feromon sabiti
        self.elitist_weight = elitist_weight  # En iyi turun ekstra feromon katkısı
        self.rng = np.random.default_rng(seed)

        # Sezgisel bilgi matrisi: eta_ij = 1 / d_ij (Sıfıra bölünmeyi önlemek için köşegen korumalı)
        with np.errstate(divide="ignore"):
            self.eta = np.where(dist_matrix > 0, 1.0 / dist_matrix, 0.0)
        self.eta_beta = np.power(self.eta, self.beta)

        # Başlangıç feromon matrisi
        _, nn_len = nearest_neighbor_tsp(dist_matrix, 0)
        tau0 = self.n_ants / nn_len
        self.pheromone = np.full((self.n_cities, self.n_cities), tau0, dtype=np.float64)
        np.fill_diagonal(self.pheromone, 0.0)

    def run(self, record_snapshots: list[int] | None = None) -> dict:
        """ACO döngüsünü çalıştırır ve yakınsama geçmişini döndürür."""
        best_tour = None
        best_length = np.inf
        history_best = []
        history_iter_mean = []
        snapshots = {}

        all_cities = np.arange(self.n_cities)

        for it in range(1, self.n_iterations + 1):
            # Cazibe matrisi: (tau^alpha) * (eta^beta)
            tau_alpha = np.power(self.pheromone, self.alpha)
            attractiveness = tau_alpha * self.eta_beta

            tours = np.zeros((self.n_ants, self.n_cities), dtype=int)
            lengths = np.zeros(self.n_ants, dtype=np.float64)

            # Başlangıç şehirlerini karıncalara rastgele dağıt
            start_cities = self.rng.integers(0, self.n_cities, size=self.n_ants)
            tours[:, 0] = start_cities

            # Her karınca için olasılıksal tur inşası
            for k in range(self.n_ants):
                visited = np.zeros(self.n_cities, dtype=bool)
                current = start_cities[k]
                visited[current] = True

                for step in range(1, self.n_cities):
                    # Ziyaret edilmemiş şehirlerin cazibeleri
                    weights = np.where(~visited, attractiveness[current], 0.0)
                    w_sum = weights.sum()

                    if w_sum <= 1e-15:
                        # Sayısal alt taşma durumunda kalan şehirlerden rastgele seç
                        unvisited = all_cities[~visited]
                        next_city = int(self.rng.choice(unvisited))
                    else:
                        probs = weights / w_sum
                        next_city = int(self.rng.choice(all_cities, p=probs))

                    tours[k, step] = next_city
                    visited[next_city] = True
                    current = next_city

                lengths[k] = calculate_tour_length(tours[k], self.dist_matrix)

            # İterasyonun en iyisini ve genel en iyiyi güncelle
            iter_best_idx = int(np.argmin(lengths))
            if lengths[iter_best_idx] < best_length:
                best_length = float(lengths[iter_best_idx])
                best_tour = tours[iter_best_idx].copy()

            history_best.append(best_length)
            history_iter_mean.append(float(np.mean(lengths)))

            # 1) Feromon Buharlaşması: Eski izler (1 - rho) oranında silinir
            self.pheromone *= (1.0 - self.rho)

            # 2) Yeni Feromon Bırakımı: Kısa tur bulan karınca daha yoğun iz bırakır
            for k in range(self.n_ants):
                delta = self.q / lengths[k]
                t = tours[k]
                t_next = np.roll(t, -1)
                self.pheromone[t, t_next] += delta
                self.pheromone[t_next, t] += delta

            # Global en iyi tura hafif pozitif geri besleme (Elitist katkı)
            if self.elitist_weight > 0 and best_tour is not None:
                e_delta = self.elitist_weight * (self.q / best_length)
                bt_next = np.roll(best_tour, -1)
                self.pheromone[best_tour, bt_next] += e_delta
                self.pheromone[bt_next, best_tour] += e_delta

            # Sayısal kararlılık için alt sınır
            np.clip(self.pheromone, 1e-10, 1e6, out=self.pheromone)
            np.fill_diagonal(self.pheromone, 0.0)

            if record_snapshots and it in record_snapshots:
                snapshots[it] = {
                    "pheromone": self.pheromone.copy(),
                    "best_tour": best_tour.copy(),
                    "best_length": best_length,
                }

        return {
            "best_tour": best_tour,
            "best_length": best_length,
            "history_best": np.array(history_best),
            "history_mean": np.array(history_iter_mean),
            "snapshots": snapshots,
        }


# ---------------------------------------------------------------------------
# 5. BENCHMARK KOŞUMU VE GRAFİKLERİN ÜRETİLMESİ
# ---------------------------------------------------------------------------
def run_benchmarks():
    print("=" * 72)
    print("BERLIN52 BENCHMARK TESTİ BAŞLATILIYOR (Global Optimum = 7542)")
    print("=" * 72)

    dist_matrix = compute_distance_matrix(BERLIN52_COORDS, tsplib_euc2d=True)
    seeds = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
    n_iterations = 150
    n_ants = 52

    # --- A) En Yakın Komşu (Nearest Neighbor) Testi ---
    t0 = time.perf_counter()
    nn_tour_0, nn_len_0 = nearest_neighbor_tsp(dist_matrix, start_city=0)
    # 10 farklı başlangıç şehriyle (seeds mod 52) En Yakın Komşu performansı
    nn_lengths = []
    nn_best_tour = nn_tour_0
    nn_best_len = nn_len_0
    for s in seeds:
        start_idx = s % len(BERLIN52_COORDS)
        t_nn, l_nn = nearest_neighbor_tsp(dist_matrix, start_city=start_idx)
        nn_lengths.append(l_nn)
        if l_nn < nn_best_len:
            nn_best_len = l_nn
            nn_best_tour = t_nn
    nn_elapsed = (time.perf_counter() - t0) / len(seeds)

    print(f"[En Yakın Komşu] Şehir 0 Başlangıçlı Mesafe: {nn_len_0:.0f} "
          f"| 10 Farklı Başlangıç En İyi: {min(nn_lengths):.0f} | Ortalama: {np.mean(nn_lengths):.1f}")

    # --- B) ACO Buharlaşma Oranı (rho = 0.1, 0.5, 0.9) Testleri ---
    configs = [
        {"label": "ACO (Düşük Buharlaşma: ρ = 0.1)", "short": "ACO_rho_0.1", "rho": 0.1, "color": PALETTE["amber"]},
        {"label": "ACO (Dengeli Buharlaşma: ρ = 0.5)", "short": "ACO_rho_0.5", "rho": 0.5, "color": PALETTE["teal"]},
        {"label": "ACO (Yüksek Buharlaşma: ρ = 0.9)", "short": "ACO_rho_0.9", "rho": 0.9, "color": PALETTE["terracotta"]},
    ]

    summary_rows = []
    detailed_rows = []
    convergence_curves = {}
    overall_best_aco_tour = None
    overall_best_aco_len = np.inf
    balanced_history_best_all = []
    balanced_history_mean_all = []

    # En Yakın Komşu satırını özet tabloya ekle
    nn_gap_best = ((min(nn_lengths) - BERLIN52_OPTIMUM) / BERLIN52_OPTIMUM) * 100.0
    nn_gap_mean = ((np.mean(nn_lengths) - BERLIN52_OPTIMUM) / BERLIN52_OPTIMUM) * 100.0
    summary_rows.append({
        "Yöntem": "En Yakın Komşu (Nearest Neighbor)",
        "Buharlaşma (ρ)": "-",
        "En İyi Mesafe": round(float(min(nn_lengths)), 1),
        "Ortalama Mesafe": round(float(np.mean(nn_lengths)), 1),
        "Standart Sapma": round(float(np.std(nn_lengths)), 1),
        "En İyi Sapma (% Gap)": round(nn_gap_best, 2),
        "Ortalama Sapma (% Gap)": round(nn_gap_mean, 2),
        "Ortalama Süre (sn)": round(nn_elapsed, 4),
    })

    for cfg in configs:
        rho = cfg["rho"]
        run_bests = []
        run_times = []
        curves_best = []
        curves_mean = []

        print(f"\n-> Çalıştırılıyor: {cfg['label']} (10 farklı seed)...")
        for idx, seed in enumerate(seeds, start=1):
            t_start = time.perf_counter()
            aco = AntColonyTSP(
                dist_matrix=dist_matrix,
                n_ants=n_ants,
                n_iterations=n_iterations,
                alpha=1.0,
                beta=4.0,
                rho=rho,
                q=100.0,
                elitist_weight=2.0,
                seed=seed,
            )
            res = aco.run()
            elapsed = time.perf_counter() - t_start

            run_bests.append(res["best_length"])
            run_times.append(elapsed)
            curves_best.append(res["history_best"])
            curves_mean.append(res["history_mean"])

            gap_pct = ((res["best_length"] - BERLIN52_OPTIMUM) / BERLIN52_OPTIMUM) * 100.0
            detailed_rows.append({
                "Yöntem": cfg["label"],
                "rho": rho,
                "Seed": seed,
                "En_Iyi_Mesafe": res["best_length"],
                "Gap_Yuzde": round(gap_pct, 2),
                "Sure_sn": round(elapsed, 3),
            })

            if res["best_length"] < overall_best_aco_len:
                overall_best_aco_len = res["best_length"]
                overall_best_aco_tour = res["best_tour"].copy()

        curves_best_arr = np.array(curves_best)
        curves_mean_arr = np.array(curves_mean)
        convergence_curves[rho] = {
            "mean_of_bests": np.mean(curves_best_arr, axis=0),
            "std_of_bests": np.std(curves_best_arr, axis=0),
            "best_of_bests": np.min(curves_best_arr, axis=0),
            "run_bests": run_bests,
            "label": cfg["label"],
            "color": cfg["color"],
        }

        if rho == 0.5:
            balanced_history_best_all = curves_best_arr
            balanced_history_mean_all = curves_mean_arr

        best_val = float(np.min(run_bests))
        mean_val = float(np.mean(run_bests))
        std_val = float(np.std(run_bests))
        best_gap = ((best_val - BERLIN52_OPTIMUM) / BERLIN52_OPTIMUM) * 100.0
        mean_gap = ((mean_val - BERLIN52_OPTIMUM) / BERLIN52_OPTIMUM) * 100.0

        summary_rows.append({
            "Yöntem": cfg["label"],
            "Buharlaşma (ρ)": str(rho),
            "En İyi Mesafe": round(best_val, 1),
            "Ortalama Mesafe": round(mean_val, 1),
            "Standart Sapma": round(std_val, 1),
            "En İyi Sapma (% Gap)": round(best_gap, 2),
            "Ortalama Sapma (% Gap)": round(mean_gap, 2),
            "Ortalama Süre (sn)": round(float(np.mean(run_times)), 3),
        })

        print(f"   Tamamlandı -> En İyi: {best_val:.0f} (Gap: %{best_gap:.2f}) | "
              f"Ortalama: {mean_val:.1f} ± {std_val:.1f} | Süre: {np.mean(run_times):.2f} sn")

    # CSV Kayıtları
    summary_df = pd.DataFrame(summary_rows)
    detailed_df = pd.DataFrame(detailed_rows)

    summary_csv_path = os.path.join(OUTPUT_DIR, "benchmark_ozet_tablo.csv")
    detailed_csv_path = os.path.join(OUTPUT_DIR, "benchmark_detayli_sonuclar.csv")
    summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")
    detailed_df.to_csv(detailed_csv_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("ÖZET BENCHMARK TABLOSU (berlin52 - Global Optimum: 7542)")
    print("=" * 72)
    print(summary_df.to_string(index=False))

    # -----------------------------------------------------------------------
    # GRAFİK 1: ACO YAKINSAMA EĞRİSİ (İterasyon vs. Mesafe)
    # -----------------------------------------------------------------------
    iters = np.arange(1, n_iterations + 1)
    best_curve_mean = np.mean(balanced_history_best_all, axis=0)
    best_curve_min = np.min(balanced_history_best_all, axis=0)
    pop_curve_mean = np.mean(balanced_history_mean_all, axis=0)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(iters, pop_curve_mean, color=PALETTE["grey"], linestyle=":", linewidth=1.8,
            label="Koloni İterasyon Ortalaması (52 Karınca)")
    ax.plot(iters, best_curve_mean, color=PALETTE["teal"], linewidth=2.4,
            label="ACO En İyi Çözüm (10 Koşum Ortalaması, ρ = 0.5)")
    ax.plot(iters, best_curve_min, color=PALETTE["slate"], linewidth=2.0, linestyle="-.",
            label=f"ACO En İyi Tekil Koşum ({best_curve_min[-1]:.0f})")

    ax.axhline(nn_len_0, color=PALETTE["terracotta"], linestyle="--", linewidth=1.8,
               label=f"En Yakın Komşu - Lokal Minimum ({nn_len_0:.0f})")
    ax.axhline(BERLIN52_OPTIMUM, color="#4A6B5D", linestyle="-", linewidth=1.6, alpha=0.85,
               label=f"Bilinen Global Optimum ({BERLIN52_OPTIMUM:.0f})")

    ax.fill_between(iters, best_curve_min, best_curve_mean, color=PALETTE["teal"], alpha=0.14)

    ax.set_title("berlin52 Üzerinde Karınca Kolonisi Yakınsama Eğrisi", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("İterasyon Sayısı", fontsize=11)
    ax.set_ylabel("Toplam Tur Mesafesi (Birim)", fontsize=11)
    ax.set_xlim(1, n_iterations)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D0D5DD", fontsize=9.5, loc="upper right")
    plt.tight_layout()
    fig1_path = os.path.join(OUTPUT_DIR, "01_yakinsama_egrisi.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # GRAFİK 2: BUHARLAŞMA ORANININ (rho) ETKİSİ (Yakınsama + Dağılım)
    # -----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    for rho in [0.1, 0.5, 0.9]:
        c_info = convergence_curves[rho]
        mean_c = c_info["mean_of_bests"]
        std_c = c_info["std_of_bests"]
        ax1.plot(iters, mean_c, color=c_info["color"], linewidth=2.3, label=c_info["label"])
        ax1.fill_between(iters, mean_c - 0.5 * std_c, mean_c + 0.5 * std_c, color=c_info["color"], alpha=0.12)

    ax1.axhline(BERLIN52_OPTIMUM, color=PALETTE["slate"], linestyle="--", linewidth=1.4,
                label=f"Global Optimum ({BERLIN52_OPTIMUM:.0f})")
    ax1.set_title("A) Buharlaşma Oranına Göre Yakınsama Hızı", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("İterasyon Sayısı", fontsize=10.5)
    ax1.set_ylabel("En İyi Tur Mesafesi (10 Koşum Ort.)", fontsize=10.5)
    ax1.set_xlim(1, n_iterations)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D0D5DD", fontsize=9)

    # Sağ panel: 10 koşumun kutu + nokta dağılımı
    rho_labels = ["Düşük\n(ρ = 0.1)", "Dengeli\n(ρ = 0.5)", "Yüksek\n(ρ = 0.9)"]
    box_data = [convergence_curves[0.1]["run_bests"],
                convergence_curves[0.5]["run_bests"],
                convergence_curves[0.9]["run_bests"]]
    box_colors = [PALETTE["amber"], PALETTE["teal"], PALETTE["terracotta"]]

    bp = ax2.boxplot(box_data, tick_labels=rho_labels, patch_artist=True, widths=0.45,
                     showfliers=False,
                     medianprops=dict(color=PALETTE["slate"], linewidth=2.0),
                     boxprops=dict(linewidth=1.2, edgecolor=PALETTE["slate"]),
                     whiskerprops=dict(linewidth=1.2, color=PALETTE["slate"]),
                     capprops=dict(linewidth=1.2, color=PALETTE["slate"]))

    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    # Bireysel koşum noktalarını üzerine ekle
    rng_jitter = np.random.default_rng(42)
    for i, (vals, col) in enumerate(zip(box_data, box_colors), start=1):
        jitter = rng_jitter.uniform(-0.08, 0.08, size=len(vals))
        ax2.scatter(np.full(len(vals), i) + jitter, vals, color=PALETTE["slate"], s=26, zorder=4, alpha=0.8)

    ax2.axhline(BERLIN52_OPTIMUM, color=PALETTE["slate"], linestyle="--", linewidth=1.3,
                label="Global Optimum (7542)")
    ax2.set_title("B) 10 Farklı Çalıştırma Sonuç Dağılımı", fontsize=12, fontweight="bold", pad=10)
    ax2.set_ylabel("Sonuç Tur Mesafesi (Birim)", fontsize=10.5)
    ax2.legend(loc="upper right", fontsize=9)

    plt.suptitle("Feromon Buharlaşma Oranının (ρ) Çözüm Kalitesine Etkisi", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig2_path = os.path.join(OUTPUT_DIR, "02_buharlasma_orani_etkisi.png")
    plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # GRAFİK 3: BERLIN52 ROTA KARŞILAŞTIRMASI (En Yakın Komşu vs. ACO)
    # -----------------------------------------------------------------------
    fig, (ax_nn, ax_aco) = plt.subplots(1, 2, figsize=(13.5, 5.8))

    def plot_tour(ax, coords, tour, title, line_color, length_val):
        closed_tour = np.append(tour, tour[0])
        ordered = coords[closed_tour]
        ax.plot(ordered[:, 0], ordered[:, 1], color=line_color, linewidth=1.8, alpha=0.88, zorder=2)
        ax.scatter(coords[:, 0], coords[:, 1], color=PALETTE["slate"], s=38, zorder=3,
                   edgecolors="#FFFFFF", linewidth=0.7)
        # Başlangıç şehrini vurgula
        start_pt = coords[tour[0]]
        ax.scatter([start_pt[0]], [start_pt[1]], color=PALETTE["amber"], s=95, zorder=4,
                   edgecolors=PALETTE["slate"], linewidth=1.2, label="Başlangıç Şehri")

        gap = ((length_val - BERLIN52_OPTIMUM) / BERLIN52_OPTIMUM) * 100.0
        ax.set_title(f"{title}\nMesafe: {length_val:.0f} (Optimumdan Sapma: %{gap:.2f})",
                     fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("X Koordinatı", fontsize=10)
        ax.set_ylabel("Y Koordinatı", fontsize=10)
        ax.legend(loc="upper right", fontsize=9)

    plot_tour(ax_nn, BERLIN52_COORDS, nn_tour_0,
              "En Yakın Komşu (Açgözlü / Lokal Minimuma Takılan)",
              PALETTE["terracotta"], nn_len_0)

    plot_tour(ax_aco, BERLIN52_COORDS, overall_best_aco_tour,
              "Karınca Kolonisi Algoritması (ACO En İyi Rota)",
              PALETTE["teal"], overall_best_aco_len)

    plt.suptitle("berlin52 (52 Şehir) Rota Karşılaştırması — Global Optimum: 7542",
                 fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig3_path = os.path.join(OUTPUT_DIR, "03_berlin52_rota_karsilastirma.png")
    plt.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # GRAFİK 4: 25 ŞEHİRLİK HARİTADA İTERASYON 1, 10, 30, 100 FEROMON İZİ
    # -----------------------------------------------------------------------
    generate_pheromone_evolution_figure()

    print("\nKaydedilen Dosyalar:")
    print(f" - {summary_csv_path}")
    print(f" - {detailed_csv_path}")
    print(f" - {fig1_path}")
    print(f" - {fig2_path}")
    print(f" - {fig3_path}")
    print(f" - {os.path.join(OUTPUT_DIR, '04_iterasyon_feromon_gelisimi.png')}")


def generate_pheromone_evolution_figure():
    """
    25 şehirlik bir haritada İterasyon 1, 10, 30 ve 100 anlarındaki feromon
    yoğunluğunu kenar kalınlığı ve opaklık olarak yan yana görselleştirir.
    """
    rng = np.random.default_rng(77)
    n_demo_cities = 25
    # Hem dış hem iç noktalar içeren 25 şehirlik dağılım (lokal tuzaklar barındıran harita)
    coords = rng.uniform(10, 90, size=(n_demo_cities, 2))

    dist_mat = compute_distance_matrix(coords, tsplib_euc2d=False)
    snapshots_to_record = [1, 10, 30, 100]

    aco_demo = AntColonyTSP(
        dist_matrix=dist_mat,
        n_ants=18,
        n_iterations=100,
        alpha=1.2,
        beta=2.0,
        rho=0.25,
        q=100.0,
        elitist_weight=1.0,
        seed=19,
    )
    res = aco_demo.run(record_snapshots=snapshots_to_record)
    snaps = res["snapshots"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    titles = {
        1: "İterasyon 1\n(Keşif Başlangıcı - Karmaşık İzler)",
        10: "İterasyon 10\n(Aday Yollar Belirginleşiyor)",
        30: "İterasyon 30\n(Zayıf Yollar Buharlaştı)",
        100: "İterasyon 100\n(En Kısa Rotaya Yakınsama)",
    }

    for ax, it in zip(axes, snapshots_to_record):
        tau = snaps[it]["pheromone"]
        best_len = snaps[it]["best_length"]
        tau_max = np.max(tau) if np.max(tau) > 0 else 1.0

        # Feromon izlerini çiz (kalınlık ve opaklık feromon yoğunluğuna bağlı)
        for i in range(n_demo_cities):
            for j in range(i + 1, n_demo_cities):
                norm_tau = tau[i, j] / tau_max
                if norm_tau > 0.04:
                    lw = 0.4 + 3.2 * (norm_tau ** 1.15)
                    alpha = min(0.92, 0.10 + 0.85 * (norm_tau ** 1.1))
                    ax.plot(
                        [coords[i, 0], coords[j, 0]],
                        [coords[i, 1], coords[j, 1]],
                        color=PALETTE["teal"],
                        linewidth=lw,
                        alpha=alpha,
                        zorder=2,
                    )

        ax.scatter(coords[:, 0], coords[:, 1], color=PALETTE["slate"], s=42, zorder=3,
                   edgecolors="#FFFFFF", linewidth=0.8)
        ax.set_title(f"{titles[it]}\nEn İyi Mesafe: {best_len:.1f}", fontsize=10.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle("Karınca Kolonisinin İterasyonlar Boyunca Feromon Yoğunluğu (Kalın Çizgi = Yoğun Feromon)",
                 fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "04_iterasyon_feromon_gelisimi.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_benchmarks()
