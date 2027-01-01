<a id="top"></a>

<div align="center">

# BRISC-Brain — Multi-Task Brain Tumor MRI Classification & Segmentation

**Sistem analisis citra MRI otak T1 berbasis Multi-Task Learning untuk klasifikasi 4 kelas tumor dan segmentasi area lesi piksel-demi-piksel, dilengkapi antarmuka web interaktif.**

[![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Encoder](https://img.shields.io/badge/Backbone-ConvNeXt--Tiny-0E7490?style=flat-square)](https://huggingface.co/timm)
[![Gradio](https://img.shields.io/badge/UI-Gradio%206-F97316?style=flat-square&logo=gradio&logoColor=white)](https://www.gradio.app/)

</div>

---

## Pratinjau Proyek

<video src="video/out/brain-mri.mp4" controls muted loop playsinline width="100%"></video>


---

## Ringkasan Dataset (BRISC 2025)

Proyek ini menggunakan dataset **BRISC 2025** (*Brain Tumor Image Segmentation & Classification*) dengan karakteristik utama:

| Komponen | Detail |
| :--- | :--- |
| **Modalitas** | Citra MRI T1-weighted (`.jpg`) & mask segmentasi biner (`.png`) |
| **Bidang Anatomis** | `axial`, `coronal`, dan `sagittal` (distribusi seimbang) |
| **Task Klasifikasi** | **5.000 train / 1.000 test** (4 kelas: `glioma`, `meningioma`, `pituitary`, `no_tumor`) |
| **Task Segmentasi** | **3.933 pasang train / 860 pasang test** (seluruh sampel tumor memiliki mask berpasangan) |
| **Resolusi Asli** | Mayoritas `512×512`, disertai resolusi non-persegi (`216×369`, `187×369`, `369×369`) |

---

## Arsitektur & Metode Model

Pipeline training pada [model/model.ipynb](model/model.ipynb) dan modul inferensi pada [model/multitask_model.py](model/multitask_model.py) menggabungkan kedua task dalam satu arsitektur efisien:

- **Arsitektur**: `segmentation_models_pytorch.Unet` dengan *shared encoder* **`tu-convnext_tiny`** (*pretrained* ImageNet) dan *auxiliary classification head* (`GlobalAvgPool` → `Dropout(0.2)` → `Linear(4)`).
- **Preprocessing (`256×256`)**: *Aspect-ratio preserving resize* (`LongestMaxSize(256)` + `PadIfNeeded(256, 256)`) agar bentuk anatomis tumor pada irisan non-persegi tidak terdistorsi, diikuti augmentasi aman MRI (`HorizontalFlip`, `Affine` ringan ±15°, `RandomBrightnessContrast`).
- **Stratified Split**: Pembagian `train` / `val` (85:15) terstratifikasi berdasarkan kombinasi `(tumor_label, plane_label)` dari `dataset/manifest.csv`.
- **Multi-Task Loss**:
  - **Klasifikasi**: `CrossEntropyLoss` dengan *balanced class weights* dan `label_smoothing=0.1`.
  - **Segmentasi**: `0.5 * BCEWithLogitsLoss` (seluruh sampel, termasuk mask nol untuk `no_tumor`) + `0.5 * MaskedDiceLoss` (khusus sampel tumor `has_mask == True`).
- **Optimasi**: `AdamW` (`lr=3e-4`, `weight_decay=1e-2`), `CosineAnnealingLR`, *gradient clipping*, dan *early stopping* berbasis skor gabungan `0.5 * Macro-F1 + 0.5 * Mean Dice`.

---

## Antarmuka Web (Gradio)

Aplikasi web di [app.py](app.py) menyediakan antarmuka inferensi lokal dengan tema **Capsule** (mendukung **Light Mode** & **Dark Mode**):

- Upload citra MRI T1 otak dan pengaturan interaktif (*Threshold* deteksi area & transparansi sorotan).
- Ringkasan hasil: kondisi terdeteksi, tingkat keyakinan (%), dan estimasi luas area lesi (%).
- Visualisasi berdampingan: **Overlay Visual** pada citra MRI, **Mask Biner**, serta **Distribusi Probabilitas** 4 kelas.

---

## Struktur Proyek

```text
BRISC-Brain/
├── app.py                      # Aplikasi web Gradio (Light/Dark Mode)
├── requirements.txt            # Dependensi Python (PyTorch, SMP, Albumentations, Gradio)
├── .gitignore                  # Pengecualian dataset, checkpoint (.pt), & folder video/
├── dataset/                    # Dataset BRISC 2025 & manifest.csv (di-ignore Git)
└── model/
    ├── model.ipynb             # Notebook training & evaluasi Multi-Task Learning
    ├── multitask_model.py      # Modul shared arsitektur, preprocessing, & inferensi
    └── best_multitask_brisc.pt # Bobot checkpoint terbaik (di-ignore Git)
```

---

## Cara Menjalankan

### 1. Instal Dependensi Python
```bash
.venv/bin/pip install -r requirements.txt
```

### 2. Jalankan Training (Opsional jika `best_multitask_brisc.pt` sudah ada)
Buka [model/model.ipynb](model/model.ipynb) dan jalankan seluruh cell secara berurutan.

### 3. Jalankan Antarmuka Web Gradio
```bash
.venv/bin/python app.py
```

---

<footer>
<div align="center">

**Disclaimer Medis:** Seluruh hasil klasifikasi, segmentasi, dan visualisasi pada proyek ini ditujukan untuk keperluan riset dan alat bantu visual semata, serta **tidak menggantikan diagnosis dokter spesialis atau tenaga medis profesional**.

Dataset mengacu pada [BRISC 2025 (Fateh et al., arXiv:2506.14318)](https://arxiv.org/abs/2506.14318).

[Kembali ke atas](#top)

</div>
</footer>
