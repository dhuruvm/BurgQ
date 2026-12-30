# Burg Mantis (`46.15M`) — Real From-Scratch Training & Ollama GGUF Test Artifacts

This folder contains the unedited empirical artifacts from training **Burg Mantis** (`46,150,144` parameters, zero base model) from scratch on a single **NVIDIA GeForce RTX 5050 Laptop GPU (`8 GB` VRAM)** using **BURG Q v2.0.0** and benchmarking its exported `GGUF v3 (Q8_0)` binary live inside **Ollama `0.40.25`**.

## Contents

| File | Description |
| --- | --- |
| [`training_summary.json`](training_summary.json) | Complete architecture config, hardware telemetry (`1,492 MiB` training VRAM, `33,341 tok/s`), 13-dataset Hugging Face manifest (`69,490` docs / `90.11M` trained tokens), loss milestones (`val_ppl: 1,087.0 -> 7.45`), and GGUF export metadata |
| [`loss_curve.csv`](loss_curve.csv) | `58` recorded milestone rows (`step 1` through `step 5,500`) covering Stage 1 Pretraining and Stage 2 Unified SFT (`train_loss`, `val_loss`, `val_ppl`, `lr`, `grad_norm`, `tokens_per_sec`, `tokens_seen_m`) |
| [`ollama_chat_benchmark.json`](ollama_chat_benchmark.json) | Raw unedited outputs, token counts, `TTFT` (`16.7–47.4 ms` warm), decode speeds (`871.5 tok/s` mean, `1,097.1 tok/s` chat peak, `1,319.4 tok/s` raw peak), `ollama ps` (`319 MiB` VRAM, `100% GPU`), and functional Python code execution verification (`PRIME_VERIFIED_OK`) across 12 chats |

For the full narrative analysis, dataset breakdown, and honest limitations, see [`docs/BURG_MANTIS_REAL_TRAINING_REPORT.md`](../../docs/BURG_MANTIS_REAL_TRAINING_REPORT.md).

Published Hugging Face GGUF & SafeTensors repository: **`https://huggingface.co/ObscuroStudio/Burg-Mantis-46M-GGUF`**
