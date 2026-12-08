# Operating Systems Case Study: AI Workload Execution & Memory Management

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1bzUm_Lj1EjX8TYDXm6kNGma9M3Ko3x-h?usp=sharing#scrollTo=AjaFcf1KrR9h)

## Overview
Proyek ini menganalisis bagaimana komponen sistem operasi mengelola beban kerja *deep learning* (pelatihan model **ResNet-50** pada dataset **CIFAR-10** menggunakan **PyTorch** di lingkungan Linux/Google Colab). 

Sesuai fokus riset **Memory Management**, eksperimen ini membedah interaksi antara *virtual memory* host (CPU RAM), *page-locked (pinned) memory*, transfer DMA melalui bus PCIe, serta manajemen alokasi dan fragmentasi VRAM pada *CUDA Caching Allocator*.

## OS & Hardware Architecture Mapping

![OS-CUDA Memory Architecture](OS & GPU Memory Management Architecture.png)

1. **User Space (Python / PyTorch):** Menjalankan proses pelatihan, mengelola *tensor*, dan memanggil API *CUDA Runtime*.
2. **Runtime & Driver Layer (CUDA Runtime + NVIDIA Driver):** Menerjemahkan alokasi memori GPU menjadi blok VRAM fisik dan mengatur *CUDA Streams*.
3. **OS Kernel (Linux):**
   - **Memory Manager:** Mengelola pemetaan *virtual-to-physical memory* (MMU/Page Table), mengunci halaman memori (*pinned memory* via `mlock`), dan mencegah *swapping* saat transfer DMA.
   - **CPU Scheduler & I/O Subsystem:** Menjadwalkan *worker threads* pemuat *batch* data dari penyimpanan ke RAM.
4. **Hardware:** CPU, System RAM, PCIe Bus (jalur DMA), dan GPU (NVIDIA Tesla T4 + VRAM).

## Experiment Modules (`os_memory_benchmark.ipynb`)
- **Module 1 — Host & GPU Memory Profiling:** Inspeksi konfigurasi memori kernel (`/proc/meminfo`), arsitektur CPU (`lscpu`), dan telemetri VRAM (`nvidia-smi`).
- **Module 2 — Pinned Memory vs. Pageable Memory (DMA Transfer):** Mengukur *latency* transfer *host-to-device* (`H2D`) dengan `pin_memory=False` vs `pin_memory=True`.
- **Module 3 — Concurrent vs. Parallel Execution:** Membandingkan eksekusi *concurrent* di satu GPU (`threading` + *CUDA Streams* + `Semaphore`) melawan eksekusi *parallel* multi-proses di CPU (`multiprocessing` dengan konteks `spawn`).
- **Module 4 — VRAM Footprint Optimization:** Mengevaluasi dampak *batch size*, *Automatic Mixed Precision* (FP16/AMP), dan pelepasan *cache allocator* (`torch.cuda.empty_cache()`) terhadap metrik `memory_allocated` vs `memory_reserved`.
- **Module 5 — Synchronization & Failure Handling:** Perlindungan *shared GPU resource* dengan `Semaphore`/`Lock`, deteksi serta perbaikan otomatis input korup (`NaN`/`Inf`), dan mekanisme *fallback* saat terjadi *CUDA Out-of-Memory* (OOM).

## How to Run
1. Klik badge **Open In Colab** di bagian atas dokumen ini.
2. Pastikan akselerator perangkat keras diatur ke **Runtime > Change runtime type > T4 GPU**.
3. Jalankan seluruh sel secara berurutan (*Runtime > Run all*).
