# Burg Mantis (`46.15M`) — Real From-Scratch Training & Ollama GGUF Benchmark

Empirical training and Ollama `GGUF v3 (Q8_0)` evaluation artifacts for **Burg Mantis** (`46,150,144` parameters, trained `100%` from scratch with **BURG Q v2.0.0** on an **NVIDIA GeForce RTX 5050 Laptop GPU**):

- [`training_summary.json`](training_summary.json) — Architecture, hardware, 13-dataset HF manifest, and final training/export metrics (`90.11M` tokens in `62.8 min`, `33,341 tok/s`, Stage 1 `val_ppl = 7.45`, Stage 2 min SFT loss `1.6015`).
- [`loss_curve.csv`](loss_curve.csv) — Step-by-step train/validation loss and perplexity curve (`step 1` → `step 5,500`).
- [`ollama_chat_benchmark.json`](ollama_chat_benchmark.json) — Live 12-turn Ollama `0.40.25` chat benchmark (`319 MiB` VRAM, `871.5 tok/s` mean / `1,097.1 tok/s` chat peak / `1,319.4 tok/s` raw peak, `PRIME_VERIFIED_OK`).
- Full report: [`docs/BURG_MANTIS_REAL_TRAINING_REPORT.md`](../../docs/BURG_MANTIS_REAL_TRAINING_REPORT.md)
- Hugging Face Hub: **`https://huggingface.co/ObscuroStudio/Burg-Mantis-46M-GGUF`**
