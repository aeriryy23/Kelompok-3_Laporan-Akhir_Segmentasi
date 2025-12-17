import cv2
import numpy as np
import matplotlib.pyplot as plt
import math


#--- 1. Fungsi Konvolusi Manual (Algoritma Inti) ---
def execute_manual_convolution(input_image, kernel_matrix):
    # Mendapatkan dimensi citra dan kernel
    img_height, img_width = input_image.shape
    ker_height, ker_width = kernel_matrix.shape
   
    # Menentukan lebar padding berdasarkan ukuran kernel
    v_pad = ker_height // 2
    h_pad = ker_width // 2
   
    # Menambahkan padding pada citra agar dimensi output tetap sama
    if ker_height == 2:
        # Khusus untuk kernel genap 2x2 seperti Roberts
        img_padded = np.pad(input_image, ((0, 1), (0, 1)), mode='constant')
    else:
        # Untuk kernel ganjil standar (3x3 dst)
        img_padded = np.pad(input_image, ((v_pad, v_pad), (h_pad, h_pad)), mode='constant')
   
    # Inisialisasi array kosong untuk menampung hasil
    result_matrix = np.zeros_like(input_image, dtype=float)
   
    # Melakukan iterasi per piksel (Sliding Window)
    for row in range(img_height):
        for col in range(img_width):
            if ker_height == 2: # Penanganan khusus Roberts
                region_of_interest = img_padded[row:row+2, col:col+2]
            else: # Penanganan kernel 3x3
                region_of_interest = img_padded[row:row+ker_height, col:col+ker_width]
           
            # Pastikan ukuran region sama dengan kernel sebelum operasi perkalian
            if region_of_interest.shape == kernel_matrix.shape:
                # Operasi konvolusi (sum of products)
                result_matrix[row, col] = np.sum(region_of_interest * kernel_matrix)
               
    return result_matrix


# --- 2. Fungsi Wrapper Deteksi Tepi ---
def run_edge_detection(input_image, algorithm_name):
    # Konversi citra ke tipe float untuk perhitungan presisi
    img_float_data = input_image.astype(float)
   
    # Definisi kernel berdasarkan metode yang dipilih
    if algorithm_name == 'Roberts':
        kernel_x = np.array([[1, 0], [0, -1]])
        kernel_y = np.array([[0, 1], [-1, 0]])
    elif algorithm_name == 'Prewitt':
        kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
    elif algorithm_name == 'Sobel':
        kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    elif algorithm_name == 'Frei-Chen':
        sqrt_2 = math.sqrt(2)
        kernel_x = np.array([[-1, 0, 1], [-sqrt_2, 0, sqrt_2], [-1, 0, 1]])
        kernel_y = np.array([[-1, -sqrt_2, -1], [0, 0, 0], [1, sqrt_2, 1]])
       
    # Hitung gradien arah X dan Y menggunakan konvolusi manual
    gradient_x = execute_manual_convolution(img_float_data, kernel_x)
    gradient_y = execute_manual_convolution(img_float_data, kernel_y)
   
    # Menghitung magnitude gradien (kekuatan tepi)
    edge_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
   
    # Normalisasi hasil ke rentang 0-255
    if edge_magnitude.max() > 0:
        edge_magnitude = (edge_magnitude / edge_magnitude.max()) * 255
       
    return edge_magnitude.astype(np.uint8)


# --- 3. Fungsi Visualisasi Grid ---
def show_segmentation_grid(window_title, image_filenames):
    detection_methods = ['Roberts', 'Prewitt', 'Sobel', 'Frei-Chen']
   
    # Membuat layout plot 4 baris x 4 kolom
    figure, ax_array = plt.subplots(4, 4, figsize=(14, 16))
   
    # Penyimpanan sementara hasil untuk perhitungan MSE nanti
    processed_images_cache = {m: [] for m in detection_methods}
   
    # Iterasi Kolom (Berdasarkan File Gambar)
    for col_index, file_path in enumerate(image_filenames):
       
        # Membaca dan mempersiapkan gambar
        raw_img = cv2.imread(file_path)
       
        if raw_img is None:
            # Buat gambar hitam kosong jika file tidak ditemukan
            gray_img = np.zeros((100, 100), dtype=np.uint8)
        else:
            # Resize gambar agar seragam
            h_orig, w_orig = raw_img.shape[:2]
            aspect_ratio = h_orig / w_orig
            raw_img = cv2.resize(raw_img, (300, int(300 * aspect_ratio)))
           
            # Konversi ke grayscale jika perlu
            if len(raw_img.shape) == 3:
                gray_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
            else:
                gray_img = raw_img


        # Iterasi Baris (Berdasarkan Metode Deteksi Tepi)
        for row_index, method_name in enumerate(detection_methods):
           
            # Jalankan algoritma deteksi tepi
            processed_img = run_edge_detection(gray_img, method_name)
           
            # Simpan hasil ke cache
            processed_images_cache[method_name].append(processed_img)
           
            # Menampilkan gambar pada subplot
            current_ax = ax_array[row_index, col_index]
            current_ax.imshow(processed_img, cmap='gray')
           
            # Atur judul kolom (hanya di baris pertama)
            if row_index == 0:
                current_ax.set_title(file_path, fontsize=10, pad=10)
           
            # Atur label baris (hanya di kolom pertama)
            if col_index == 0:
                current_ax.set_ylabel(method_name, fontsize=12, fontweight='bold', labelpad=10)
           
            # Hilangkan ticks sumbu
            current_ax.set_xticks([])
            current_ax.set_yticks([])


    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.show()
   
    return processed_images_cache


# --- 4. Fungsi Perhitungan MSE ---
def compute_mse_error(img_a, img_b):
    # Validasi dimensi gambar harus sama
    if img_a.shape != img_b.shape:
        return -1
   
    # Hitung selisih kuadrat antar piksel
    error_diff = np.sum((img_a.astype("float") - img_b.astype("float")) ** 2)
    # Bagi dengan total piksel untuk mendapatkan rata-rata
    error_diff /= float(img_a.shape[0] * img_a.shape[1])
   
    return error_diff


# --- 5. Fungsi Visualisasi Grafik MSE ---
def display_mse_chart(method_labels, gauss_errors, snp_errors):
    x_positions = np.arange(len(method_labels))  # Posisi label X
    bar_width = 0.35  # Lebar batang grafik


    chart_fig, chart_ax = plt.subplots(figsize=(10, 6))
    bars_1 = chart_ax.bar(x_positions - bar_width/2, gauss_errors, bar_width, label='Gaussian Noise', color='skyblue')
    bars_2 = chart_ax.bar(x_positions + bar_width/2, snp_errors, bar_width, label='Salt & Pepper Noise', color='salmon')


    # Konfigurasi label dan judul grafik
    chart_ax.set_ylabel('Nilai Mean Squared Error (MSE)')
    chart_ax.set_title('Perbandingan MSE Berdasarkan Metode Deteksi Tepi')
    chart_ax.set_xticks(x_positions)
    chart_ax.set_xticklabels(method_labels)
    chart_ax.legend()


    # Fungsi pembantu untuk menampilkan nilai di atas batang
    def attach_value_labels(rects):
        for rect in rects:
            height_val = rect.get_height()
            chart_ax.annotate(f'{height_val:.1f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height_val),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')


    attach_value_labels(bars_1)
    attach_value_labels(bars_2)


    chart_fig.tight_layout()
    plt.show()


# --- 6. Eksekusi Utama ---


# Daftar file input
landscape_files = [
    "ls.jpg",          # Indeks 0
    "ls-grey.jpg",     # Indeks 1
    "ls-gss.jpg",      # Indeks 2
    "ls-sp.jpg"        # Indeks 3
]


print("Memproses Kelompok Landscape...")
# Menjalankan pemrosesan batch dan visualisasi
processing_results = show_segmentation_grid("Kelompok Landscape", landscape_files)


print("\n--- Analisis Nilai MSE ---")
print("Perbandingan dilakukan terhadap hasil segmentasi 'ls-grey.jpg' sebagai referensi.\n")


algo_list = ['Roberts', 'Prewitt', 'Sobel', 'Frei-Chen']


# Cetak Header Tabel
print(f"{'Metode':<12} | {'MSE Gaussian':<15} | {'MSE Salt & Pepper':<15}")
print("-" * 50)


# List penampung data untuk grafik
mse_gauss_values = []
mse_snp_values = []


for algo in algo_list:
    # Ambil hasil olahan dari cache
    reference_image = processing_results[algo][1] # Referensi
    gaussian_image = processing_results[algo][2]  # Noise Gaussian
    snp_image = processing_results[algo][3]       # Noise S&P
   
    # Kalkulasi nilai MSE
    val_mse_gauss = compute_mse_error(reference_image, gaussian_image)
    val_mse_snp = compute_mse_error(reference_image, snp_image)
   
    # Masukkan ke list
    mse_gauss_values.append(val_mse_gauss)
    mse_snp_values.append(val_mse_snp)
   
    print(f"{algo:<12} | {val_mse_gauss:<15.2f} | {val_mse_snp:<15.2f}")


# Tampilkan grafik batang
print("\nMenampilkan Grafik Perbandingan MSE...")
display_mse_chart(algo_list, mse_gauss_values, mse_snp_values)




# --- Tambahan Fungsionalitas ---


# --- 7. Fungsi Filter Manual ---


def apply_mean_filter_manual(input_img):
    # Filter Mean adalah konvolusi dengan kernel rata-rata (semua elemen bernilai sama)
    avg_kernel = np.ones((3, 3), dtype=float) / 9.0
    # Menggunakan fungsi konvolusi manual yang sudah dibuat sebelumnya
    return execute_manual_convolution(input_img, avg_kernel).astype(np.uint8)


def apply_median_filter_manual(input_img, k_size=3):
    h_img, w_img = input_img.shape
    padding_size = k_size // 2
   
    # Padding citra dengan mode edge (mengulang pinggiran)
    img_padded = np.pad(input_img, ((padding_size, padding_size), (padding_size, padding_size)), mode='edge')
    output_matrix = np.zeros_like(input_img)
   
    # Proses sliding window manual
    for r in range(h_img):
        for c in range(w_img):
            # Mengambil area jendela tetangga
            window_area = img_padded[r:r+k_size, c:c+k_size]
           
            # Ratakan array 2D menjadi 1D
            flattened_window = window_area.flatten()
           
            # Urutkan nilai piksel secara ascending
            sorted_pixels = np.sort(flattened_window)
           
            # Ambil nilai yang berada di posisi tengah
            median_value = sorted_pixels[len(sorted_pixels) // 2]
            output_matrix[r, c] = median_value
           
    return output_matrix


# --- 8. Helper untuk Memuat Gambar ---
def load_resize_image(file_path, target_width=300):
    temp_img = cv2.imread(file_path)
    if temp_img is None:
        return None
   
    # Hitung aspek rasio agar gambar tidak gepeng
    h_temp, w_temp = temp_img.shape[:2]
    ratio = h_temp / w_temp
   
    # Resize gambar
    resized_img = cv2.resize(temp_img, (target_width, int(target_width * ratio)))
   
    # Pastikan output adalah Grayscale
    if len(resized_img.shape) == 3:
        return cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)
    return resized_img


# --- 9. Eksekusi Tahap Akhir (MSE Lanjut & Plotting) ---


# Memuat semua gambar referensi
ref_gray_img = load_resize_image("ls-grey.jpg")
gaussian_noise_img = load_resize_image("ls-gss.jpg")
snp_noise_img = load_resize_image("ls-sp.jpg")


# Cek ketersediaan file
if (ref_gray_img is None) or (gaussian_noise_img is None) or (snp_noise_img is None):
    print("Error Salah satu file gambar tidak ditemukan.")
else:
    # A. Tahap Pra-pemrosesan (Denoising)
    print("Sedang melakukan filtering manual (Mean & Median)...")
   
    # Terapkan filter pada gambar Salt & Pepper
    snp_filtered_median = apply_median_filter_manual(snp_noise_img)
    snp_filtered_mean = apply_mean_filter_manual(snp_noise_img)


    detection_algos = ['Roberts', 'Prewitt', 'Sobel', 'Frei-Chen']
   
    # Struktur data untuk menyimpan hasil plot
    plotting_data = {
        'S&P Raw': [],
        'Gaussian Raw': [],
        'S&P Median': [],
        'S&P Mean': []
    }
   
    print("\n--- Hasil Perbandingan MSE (4 Skenario) ---")
   
    # Membuat Header Tabel
    table_header = f"{'Metode':<10} | {'1. S&P Raw':<12} | {'2. Gauss Raw':<12} | {'3. S&P Median':<12} | {'4. S&P Mean':<12}"
    print(table_header)
    print("-" * 70)


    for algo in detection_algos:
        # 1. Segmentasi pada Citra Referensi
        seg_result_ref = run_edge_detection(ref_gray_img, algo)
       
        # 2. Segmentasi pada Citra S&P (Tanpa Filter)
        seg_result_snp = run_edge_detection(snp_noise_img, algo)
       
        # 3. Segmentasi pada Citra Gaussian (Tanpa Filter)
        seg_result_gauss = run_edge_detection(gaussian_noise_img, algo)
       
        # 4. Segmentasi pada Citra S&P + Filter Median
        seg_result_snp_median = run_edge_detection(snp_filtered_median, algo)
       
        # 5. Segmentasi pada Citra S&P + Filter Mean
        seg_result_snp_mean = run_edge_detection(snp_filtered_mean, algo)
       
        # Perhitungan MSE untuk setiap skenario
        score_mse_1 = np.mean((seg_result_ref.astype(float) - seg_result_snp.astype(float)) ** 2)
        score_mse_2 = np.mean((seg_result_ref.astype(float) - seg_result_gauss.astype(float)) ** 2)
        score_mse_3 = np.mean((seg_result_ref.astype(float) - seg_result_snp_median.astype(float)) ** 2)
        score_mse_4 = np.mean((seg_result_ref.astype(float) - seg_result_snp_mean.astype(float)) ** 2)
       
        # Simpan skor ke dictionary plot
        plotting_data['S&P Raw'].append(score_mse_1)
        plotting_data['Gaussian Raw'].append(score_mse_2)
        plotting_data['S&P Median'].append(score_mse_3)
        plotting_data['S&P Mean'].append(score_mse_4)
       
        # Cetak baris data
        data_row = f"{algo:<10} | {score_mse_1:<12.2f} | {score_mse_2:<12.2f} | {score_mse_3:<12.2f} | {score_mse_4:<12.2f}"
        print(data_row)


    # --- B. Menampilkan Visualisasi Grafik Akhir ---
    print("\nMenampilkan Grafik Perbandingan...")
   
    x_locs = np.arange(len(detection_algos))  # Lokasi X
    b_width = 0.2  # Lebar tiap batang
   
    final_fig, final_ax = plt.subplots(figsize=(12, 7))
   
    # Plotting 4 batang berdampingan
    rects_a = final_ax.bar(x_locs - 1.5*b_width, plotting_data['S&P Raw'], b_width, label='1. S&P Raw', color='#ff9999')
    rects_b = final_ax.bar(x_locs - 0.5*b_width, plotting_data['Gaussian Raw'], b_width, label='2. Gaussian Raw', color='#66b3ff')
    rects_c = final_ax.bar(x_locs + 0.5*b_width, plotting_data['S&P Median'], b_width, label='3. S&P Median', color='#99ff99')
    rects_d = final_ax.bar(x_locs + 1.5*b_width, plotting_data['S&P Mean'], b_width, label='4. S&P Mean', color='#ffcc99')


    # Konfigurasi Label
    final_ax.set_ylabel('Mean Squared Error (MSE)')
    final_ax.set_title('Perbandingan Efektivitas Filter dan Noise pada Deteksi Tepi')
    final_ax.set_xticks(x_locs)
    final_ax.set_xticklabels(detection_algos)
    final_ax.legend()
   
    final_ax.grid(axis='y', linestyle='--', alpha=0.7)


    final_fig.tight_layout()
    plt.show()
