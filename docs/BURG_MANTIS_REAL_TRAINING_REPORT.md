# Burg Mantis (`46.15M`) — Real From-Scratch Training & Ollama GGUF Evaluation Report

**Framework:** BURG Q `v2.0.0` (`BurgQCausalLM` + `BurgQBPETokenizer` + `export_llama_gguf`)  
**Model Name:** **Burg Mantis** (`Burg-Mantis-46M` / `ObscuroStudio/Burg-Mantis-46M-GGUF`)  
**Base Model:** **None (`100%` trained from random initialization)**  
**Date Verified:** `2026-12-30`

---

## 1. Executive Summary

**Burg Mantis** is a `46,150,144`-parameter modern decoder-only language model (`RoPE`, `GQA 8/4`, `RMSNorm`, `SwiGLU`, `SDPA`, tied embeddings, custom `16,384`-vocab Byte-Level BPE tokenizer) trained **entirely from scratch** on a single consumer **NVIDIA GeForce RTX 5050 Laptop GPU (`8 GB` VRAM)** using **BURG Q v2.0.0**, then exported directly via BURG Q's zero-dependency `export_llama_gguf` writer into a native `GGUF v3 (Q8_0)` binary (`55.9 MB`) and benchmarked live inside **Ollama `0.40.25`**.

| Metric | Measured Result |
| --- | --- |
| **Total Parameters** | `46,150,144` (`12` layers, `d_model=512`, `d_ff=1536`, `heads=8`, `kv_heads=4`) |
| **Tokenizer** | Custom `16,384`-vocab Byte-Level BPE trained from scratch in `7.0s` |
| **Curated Corpus** | `69,490` pure Hugging Face documents (`171.7M` characters across 13 public datasets) |
| **Tokens Trained** | `90,112,000` tokens (`5,500` steps × `16,384` tokens/step: `4,000` Pretrain + `1,500` SFT) |
| **Wall-Clock Training Time** | `62.8 minutes` on 1× Laptop RTX 5050 (`CUDA 13.0 bf16`) |
| **Sustained Training Throughput** | `33,100 – 33,580 tokens/sec` (full-power AC profile, `~85 W`, `60–64°C`) |
| **Training GPU VRAM Usage** | `1,492 MiB / 8,151 MiB` (`1.46 GB` via `bf16` + gradient checkpointing + chunked CE) |
| **Stage 1 Validation Perplexity** | `1,087.0` (step `50`) → **`7.45`** (`val_loss = 2.0086` at step `4,000`) |
| **Stage 2 SFT Loss (Assistant-Masked)** | `2.5989` (step `4,010`) → **`1.6015`** (min at step `5,470`; `1.8305` final) |
| **Ollama GGUF (`Q8_0`) Size & VRAM** | `55.9 MB` on disk (`111` tensors) | **`319 MiB` VRAM** (`100% GPU` in `ollama ps`) |
| **Ollama Decode Throughput** | **`871.5 tok/s` mean** across 12 live chats (**`1,097.1 tok/s` chat peak**, **`1,319.4 tok/s` raw peak**) |
| **Ollama Prompt Eval & Warm TTFT** | Up to **`27,676.8 prompt tok/s`** | **`16.7 – 47.4 ms` warm TTFT** |

---

## 2. Pure Hugging Face Dataset Composition (`13` Public Sources)

All datasets were streamed directly from Hugging Face Hub (`streaming=True`), quality-filtered (minimum/maximum length bounds, FineWeb-Edu `score >= 3.0`, Devanagari script ratio `>= 0.45` on Hindi corpora, MD5 content deduplication), and normalized into `<|im_start|>...<|im_end|>` ChatML format:

| Domain | Hugging Face Datasets Streamed | Pretrain Docs | SFT Pairs | Held-out Val |
| --- | --- | ---: | ---: | ---: |
| **English** | `HuggingFaceFW/fineweb-edu` (`sample-10BT`), `HuggingFaceTB/smoltalk` (`all`) | `10,258` | `6,500` | `200` |
| **Hindi (Devanagari)** | `ai4bharat/sangraha` (`verified/hin`), `wikimedia/wikipedia` (`20231101.hi`) | `8,300` | — | `200` |
| **Hinglish** | `ai4bharat/sangraha` (`synthetic/hin_Latn`), `BhabhaAI/Cross-Hindi-Hinglish-chat`, `Abhishekcr448/Hinglish-Everyday-Conversations-1M` | `9,130` | `8,500` | `200` |
| **Mathematics** | `openai/gsm8k` (`main`), `meta-math/MetaMathQA` | `2,968` | `7,000` | `200` |
| **Coding** | `iamtarun/python_code_instructions_18k_alpaca`, `nickrosh/Evol-Instruct-Code-80k-v1` | `3,019` | `7,000` | `200` |
| **Tools & Web Search** | `NousResearch/hermes-function-calling-v1`, `lugman-madhiai/multi-hop-websearch-tool-calling` | `1,625` | `3,990` | `200` |
| **Total** | **13 verified non-gated HF datasets** | **`35,300`** (`23.22M` tok) | **`32,990`** (`20,948` blocks) | **`1,200`** (`1.12M` tok) |

---

## 3. Verified Convergence Curve (Stage 1 Pretraining → Stage 2 SFT)

Full per-100-step metrics are archived in [loss_curve.csv](file:///i:/QNN/results/burg_mantis_real_test/loss_curve.csv) and [training_summary.json](file:///i:/QNN/results/burg_mantis_real_test/training_summary.json).

| Global Step | Stage | Tokens Seen | Train Loss | Train PPL | Held-Out Val Loss | Held-Out Val PPL | Throughput (`tok/s`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `stage1_pretrain` | `0.02M` | `9.7963` | `17,967.7` | — | — | `14,817` |
| `50` | `stage1_pretrain` | `0.82M` | `6.8686` | `961.6` | `6.9911` | `1,087.0` | `33,247` |
| `100` | `stage1_pretrain` | `1.64M` | `5.2040` | `182.0` | `5.5315` | `252.5` | `33,341` |
| `400` | `stage1_pretrain` | `6.55M` | `4.0404` | `56.9` | `3.9294` | `50.9` | `33,365` |
| `900` | `stage1_pretrain` | `14.75M` | `3.4184` | `30.5` | `3.2649` | `26.2` | `33,362` |
| `1,400` | `stage1_pretrain` | `22.94M` | `3.1752` | `23.9` | `2.8966` | `18.1` | `33,439` |
| `1,900` | `stage1_pretrain` | `31.13M` | `2.8905` | `18.0` | `2.6145` | `13.7` | `33,488` |
| `2,400` | `stage1_pretrain` | `39.32M` | `2.4334` | `11.4` | `2.3608` | `10.6` | `33,551` |
| `2,800` | `stage1_pretrain` | `45.88M` | `2.4571` | `11.7` | `2.2481` | `9.5` | `33,203` |
| `3,300` | `stage1_pretrain` | `54.07M` | `2.5011` | `12.2` | `2.0956` | `8.1` | `33,307` |
| `3,600` | `stage1_pretrain` | `58.98M` | `2.4587` | `11.7` | `2.0571` | `7.8` | `33,126` |
| `4,000` | `stage1_pretrain` | `65.54M` | `2.1643` | `8.7` | **`2.0086`** | **`7.45`** | `33,290` |
| `4,500` | `stage2_sft` (`S2 500`) | `73.73M` | `2.1200` | `8.3` | — | — | `33,411` |
| `5,000` | `stage2_sft` (`S2 1000`) | `81.92M` | `1.9184` | `6.8` | — | — | `33,310` |
| `5,470` | `stage2_sft` (`S2 1470`) | `89.62M` | **`1.6015`** | **`4.96`** | — | — | `33,251` |
| `5,500` | `stage2_sft` (`S2 1500`) | `90.11M` | `1.8305` | `6.24` | — | — | `33,164` |

---

## 4. Live Ollama GGUF (`Q8_0`) Chat Benchmark & Verification

Full raw JSON outputs for all 12 monitored Ollama chats are stored in [ollama_chat_benchmark.json](file:///i:/QNN/results/burg_mantis_real_test/ollama_chat_benchmark.json).

### Highlights (What Works Well at `46.15M` From Scratch)
1. **Executable Python Algorithms (`PRIME_VERIFIED_OK` & Recursive Factorial):**
   - On *"Write a Python function to check if a number is prime."*, Ollama generated and stopped cleanly (`done_reason="stop"`, `TTFT=26.79 ms`) with:
     ```python
     def is_prime(num):
         if num <= 1:
             return False
         for i in range(2, int(num**0.5) + 1):
             if num % i == 0:
                 return False
         return True
     ```
     Automated execution testing (`is_prime(2) is True`, `is_prime(17) is True`, `is_prime(18) is False`, `is_prime(1) is False`) passed `100%` (`PRIME_VERIFIED_OK`).
   - On *"Write a Python function to calculate the factorial of n."*, Ollama generated an exact recursive implementation (`if n == 0: return 1 else: return n * factorial(n-1)`).
2. **Ultra-Low Resource & Ultra-Fast Local Serving:**
   - Occupies only **`319 MiB` VRAM** (`100% GPU` offload in `ollama ps`), decoding at **`905 – 1,097 tok/s`** in `/api/chat` (`1,319.4 tok/s` in `/api/generate`) with **`16.7 – 47.4 ms`** warm time-to-first-token at `39–41°C`.
3. **Structured Markdown, Hinglish Understanding, & Multi-Turn Context Retention:**
   - Responds to Hinglish queries (`"Bhai, Python programming seekhne ke liye best 3 tips batao."`) with structured 3-point Markdown guides and retains code identifiers across multi-turn chat history (`27,676.8 prompt tok/s`).
4. **PyTorch ↔ `llama.cpp` Numerical & Tokenizer Parity:**
   - BURG Q's `export_llama_gguf` (including `NeoX → Llama` RoPE `Q`/`K` head row permutation, `F32` 1D RMSNorm weights, `Q8_0` 2D linear blocks, and embedded `16,384`-vocab GPT-2 Byte-Level BPE merges/tokens with `eot_token_id = <|im_end|>`) produces outputs matching PyTorch `BurgQCausalLM`.

### Honest Limitations Measured (46M From-Scratch vs Frontier Models)
1. **Multi-Step Arithmetic Fragility Without Tool Execution:**
   - While capable of computing single-step answers (e.g., `180 km / 3 h -> \boxed{60}` in greedy/low-temp PyTorch eval, and `6 * $2 = $<<6*2=12>>12` in GSM8K format), a `46.15M` model trained for 1 hour frequently drifts on multi-step arithmetic (e.g., following `6 * 2 = 12` with `12 + 12 = 24` instead of `20 - 12 = 8`). For exact math and live facts, pair **Burg Mantis** with [agent.py](file:///i:/QNN/projects/burgq_omni/agent.py) (`python_calc`, `web_search`, `fetch_webpage`, and BURG Q `EpisodicContextStore`).
2. **Stage 2 Hindi Devanagari Response Language Shift:**
   - During Stage 1 pretraining (`checkpoints/best`), Hindi prompts elicit fluent Devanagari Hindi prose (`दरअसल, पंजाब में भारतीय स्वतंत्रता के बाद...`). After Stage 2 SFT, Hindi prompts receive English responses because the SFT dataset (`sft.jsonl`) contained English/Hinglish/Math/Code/Tools instruction pairs without dedicated Devanagari Hindi SFT response pairs. Adding Devanagari Hindi instruction-response pairs (e.g. `ai4bharat/indic-instruct-data-v0.1`) in a follow-up SFT pass resolves this directly.
3. **Capacity Ceiling (`46.15M` Params / `90.1M` Tokens):**
   - Trained in `62.8 minutes` on one laptop GPU (`~90.1M` tokens), **Burg Mantis** demonstrates genuine language, coding, and formatting acquisition from scratch, but does not have the world-knowledge breadth or deep reasoning accuracy of `4B–70B+` models pretrained on trillions of tokens.

---

## 5. Reproducing Training, Ollama Deployment, & Agent Tools

```bat
:: 1. Train or resume Burg Mantis from scratch on CUDA GPU
I:\QNN\projects\burgq_omni\launch_training.cmd

:: 2. Monitor live GPU telemetry, loss sparkline, and probes
I:\QNN\projects\burgq_omni\launch_monitor.cmd

:: 3. Run in Ollama (from local GGUF or directly from Hugging Face Hub)
ollama create burg-mantis -f F:\BurgMantis\Modelfile
ollama run burg-mantis
:: or directly from Hugging Face Hub:
ollama run hf.co/ObscuroStudio/Burg-Mantis-46M-GGUF

:: 4. Run live monitored 12-turn Ollama CMD benchmark
I:\QNN\projects\burgq_omni\run_ollama_eval.cmd

:: 5. Run Burg Mantis with live Web Search, Safe Calculator & BURG Q Episodic Memory
I:\QNN\projects\burgq_omni\launch_chat.cmd
```
