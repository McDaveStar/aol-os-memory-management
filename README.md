# Operating Systems Case Study: AI Workload Execution & Memory Management

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/McDaveStar/aol-os-memory-management/blob/main/os_memory_benchmark.ipynb)

## Overview
Proyek ini menganalisis bagaimana komponen sistem operasi mengelola beban kerja *deep learning* menggunakan **PyTorch** dan arsitektur **ResNet-50** pada lingkungan Linux/Google Colab. Dataset publik **CIFAR-10** (`4.096` sampel pertama dari data latih) digunakan untuk mengukur jalur transfer data *host-to-device*, sementara *profiling* VRAM menjalankan satu langkah *forward–backward* terkontrol pada resolusi `224×224` (bukan pelatihan penuh hingga konvergen).

Sesuai fokus **Memory Management**, eksperimen ini membedah interaksi antara *virtual memory* host (CPU RAM tanpa ruang *swap*), *page-locked (pinned) memory*, transfer DMA melalui bus PCIe, isolasi ruang alamat proses, serta manajemen alokasi dan pelepasan *cache* VRAM pada *CUDA Caching Allocator*.

## OS & Hardware Architecture Mapping

![OS-CUDA Memory Architecture](./os_cuda_architecture.png)

1. **User Space (Python / PyTorch):** Menjalankan proses Python, mengelola *tensor*, dan memanggil API *CUDA Runtime*.
2. **Runtime & Driver Layer (CUDA Runtime + NVIDIA Driver):** Menerjemahkan alokasi memori GPU menjadi blok VRAM fisik (`Allocated` vs `Reserved`) dan mengatur *CUDA Streams*.
3. **OS Kernel (Linux):**
   - **Memory Manager:** Mengelola pemetaan *virtual-to-physical memory* (MMU/Page Table), mengunci halaman memori (*pinned memory* via `mlock`), dan mencegah *swapping* saat transfer DMA.
   - **CPU Scheduler & I/O Subsystem:** Menjadwalkan *worker threads* pemuat *batch* data dari disk/*page cache* ke RAM.
4. **Hardware:** CPU, System RAM, PCIe Bus (jalur DMA), dan GPU (NVIDIA Tesla T4 + VRAM).

## Experiment Modules (`os_memory_benchmark.ipynb`)
- **Cell 1 — Host & GPU Memory Profiling:** Inspeksi konfigurasi memori kernel (`/proc/meminfo`), metadata OS/CPU (`platform`, `os.cpu_count()`), properti CUDA (`torch.cuda.get_device_properties`), dan telemetri VRAM (`nvidia-smi`).
- **Cell 2 — Architecture Diagram Generation:** Menghasilkan diagram blok `./os_cuda_architecture.png`.
- **Cell 3 — Pinned Memory vs. Pageable Memory (DMA Transfer):** Mengukur latensi transfer *host-to-device* (`H2D`) pada `4.096` sampel CIFAR-10 (`48.0 MiB` dalam `float32`, `batch_size=128`, `num_workers=2`) dengan `1` *batch warm-up* dan rata-rata `3` pengulangan untuk `pin_memory=False` vs `pin_memory=True`.
- **Cell 4 — Concurrent vs. Parallel Execution:** Membandingkan eksekusi *concurrent* dalam satu ruang alamat proses (`threading` + *CUDA Streams* + `Semaphore(2)`) melawan eksekusi *parallel* multi-proses di CPU (`multiprocessing` dengan konteks `spawn`).
- **Cell 5 — VRAM Footprint Optimization:** Mengevaluasi `BS 32` dan `BS 64` (ResNet-50, input `224×224`) pada FP32 vs *Automatic Mixed Precision* (FP16/AMP), membandingkan `memory_allocated` dan `memory_reserved` saat puncak, setelah `del`, dan setelah `torch.cuda.empty_cache()`.
- **Cell 6 — Synchronization & Failure Handling:** Perlindungan *shared resource* dengan `Semaphore`/`Lock` (bersama Cell 4), sanitasi input korup (`NaN`/`Inf` pada `16×3×32×32`), dan *fault injection* beban `512×3×512×512` untuk memicu `CUDA OutOfMemoryError` asli dengan *fallback* *micro-batch* CPU (`batch[:4]`).
- **Cell 7 — Results Visualization:** Menghasilkan grafik ringkasan `./os_memory_benchmark_results.png` langsung dari variabel hasil Cell 3 dan Cell 5.

## Benchmark Results (NVIDIA Tesla T4 — Shared Colab VM)

Lingkungan pengujian: `Linux-6.6.159+-x86_64-with-glibc2.39`, Python `3.13.18`, PyTorch `2.14.1+cu130` (CUDA runtime `13.0`), `2` *logical CPU cores*, RAM host `MemTotal: 13286932 kB` (`MemAvailable: 10831688 kB`, `SwapTotal: 0 kB`), GPU `Tesla T4` (`14912.7 MiB` VRAM terdeteksi PyTorch; driver `580.82.07`, `15360 MiB` total pada `nvidia-smi`). Pengukuran dilakukan pada VM bersama Google Colab.

![Benchmark Results](./os_memory_benchmark_results.png)

### 1. DMA Transfer (`H2D`) & Concurrency vs. Parallelism
- **Pageable (`pin_memory=False`):** rata-rata `0.8308s` (`runs=[0.8399, 0.8213, 0.8312]`).
- **Pinned (`pin_memory=True`):** rata-rata `1.2522s` (`runs=[1.2772, 1.3051, 1.1743]`, rasio `0.66x`). Karena timer membungkus seluruh iterasi `DataLoader` (`num_workers=2`) pada VM dengan `2` *logical CPU cores* dan *payload* kecil (`48.0 MiB`), biaya penyalinan ke *pinned buffer* per *batch* dan IPC *worker* lebih besar daripada penghematan transfer PCIe.
- **Concurrent (`Threads + Semaphore(2) + Streams`):** `0.1165s` pada satu ruang alamat (`PID [472]`).
- **Parallel (`multiprocessing spawn`, 2 workers):** `2.8254s` pada ruang alamat terpisah (`PID [11487, 11488]`), didominasi *overhead* pembuatan proses baru dan inisialisasi ulang interpreter Python/PyTorch untuk matriks kecil.

### 2. VRAM Profiling & CUDA Caching Allocator (`ResNet-50`, `224×224`)

| Konfigurasi | Peak Allocated | Peak Reserved | After `del` (`Alloc / Res`) | After `empty_cache()` (`Res`) |
| :--- | ---: | ---: | ---: | ---: |
| `BS 32` — FP32 | `2828.3 MiB` | `3374.0 MiB` | `48.8 / 3374.0 MiB` | `134.0 MiB` |
| `BS 32` — FP16 (AMP) | `1568.2 MiB` | `1962.0 MiB` | `48.8 / 1962.0 MiB` | `134.0 MiB` |
| `BS 64` — FP32 | `5458.2 MiB` | `6416.0 MiB` | `48.8 / 6416.0 MiB` | `134.0 MiB` |
| `BS 64` — FP16 (AMP) | `2975.8 MiB` | `3346.0 MiB` | `48.8 / 3346.0 MiB` | `134.0 MiB` |

- Penggunaan FP16 (AMP) menurunkan `Peak Allocated` sebesar `44.6%` pada `BS 32` dan `45.5%` pada `BS 64`.
- Setelah `del`, `Allocated` turun ke `48.8 MiB` di keempat pengujian, sementara `Reserved` tetap tertahan oleh *CUDA Caching Allocator* hingga `torch.cuda.empty_cache()` melepas `6282.0 MiB` (`97.9%`) blok *cache* pada `BS 64 FP32` (`6416.0 MiB` ke `134.0 MiB`).

### 3. Fault Injection & Recovery
- **Corrupt Input (`NaN`):** terdeteksi dan disanitasi (`output=(16, 10)`, `error_flag=True`, `fallback=False`).
- **CUDA OOM (`512×3×512×512`):** memicu `CUDA OutOfMemoryError`, membersihkan *cache* VRAM, lalu pulih melalui *micro-batch* CPU (`output=(4, 10)`, `error_flag=True`, `fallback=True`) agar RAM host tanpa *swap* (`SwapTotal: 0 kB`) tetap aman.

## How to Run
1. Klik badge **Open In Colab** di bagian atas dokumen ini.
2. Pastikan akselerator perangkat keras diatur ke **Runtime > Change runtime type > T4 GPU**.
3. Jalankan seluruh sel dari kondisi bersih melalui **Runtime > Restart session and run all** (Cell 2 dan Cell 7 otomatis menyimpan `./os_cuda_architecture.png` dan `./os_memory_benchmark_results.png`).
