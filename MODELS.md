# Model Configuration Guide

## Recommended Setups

### 16GB RAM Laptop (CPU-only, no GPU)

```env
PRIMARY_MODEL=qwen2.5:7b-instruct-q4_K_M
REASONING_MODEL=qwen2.5:7b-instruct-q4_K_M
EMBEDDING_MODEL=nomic-embed-text
```

Pull commands:
```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull nomic-embed-text
```

Expect ~30-60s per LLM call on CPU.

---

### 8GB VRAM GPU (RTX 3070 / 4060 etc.)

```env
PRIMARY_MODEL=qwen2.5:7b-instruct-q4_K_M
REASONING_MODEL=qwen2.5:7b-instruct-q4_K_M
EMBEDDING_MODEL=bge-m3
```

Both models fit in 8GB. Fast inference.

---

### 16GB VRAM GPU (RTX 3090 / 4080 / A4000)

```env
PRIMARY_MODEL=qwen2.5:7b-instruct-q4_K_M
REASONING_MODEL=deepseek-r1:14b-qwen-distill-q4_K_M
EMBEDDING_MODEL=bge-m3
```

This is the full setup. Both models loaded simultaneously.

---

### 24GB+ VRAM (A100, RTX 4090)

```env
PRIMARY_MODEL=qwen2.5:14b-instruct-q4_K_M
REASONING_MODEL=deepseek-r1:32b-qwen-distill-q4_K_M
EMBEDDING_MODEL=bge-m3
```

Maximum quality setup.

---

## Alternative Models

| Role | Alternative | Notes |
|---|---|---|
| Primary | `llama3.2:3b` | Smaller, faster, less capable |
| Primary | `phi3.5:3.8b` | Microsoft, very fast |
| Reasoning | `qwq:32b-q4_K_M` | Alibaba reasoning model |
| Reasoning | `gemma2:9b` | Google, good balance |
| Embeddings | `nomic-embed-text` | Smaller, faster than bge-m3 |
| Embeddings | `mxbai-embed-large` | Good quality, medium size |

## Pull All Models

```bash
# Minimum setup (any hardware)
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull nomic-embed-text

# Full setup
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull deepseek-r1:14b-qwen-distill-q4_K_M
ollama pull bge-m3
```
