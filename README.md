# Custom Protein Masked Language Model (MLM) from Scratch

A high-performance, modular PyTorch implementation of a sequence-level Transformer utilizing Masked Language Modeling (MLM) principles—similar to foundation models like ESM-2—tailored for biological sequence optimization.

## 🚀 Key Engineering Features
* **Dynamic Masking Strategy:** Implements an on-the-fly 15% dynamic masking protocol optimized for tokenized vocabulary variants, preventing overfitting during sequence-to-sequence training.
* **Hardware & Compute Optimization:** Engineered with **PyTorch Automatic Mixed Precision (AMP)** via `torch.cuda.amp` for dynamically scaled FP16 training, drastically reducing VRAM overhead and maximizing throughput on modern CUDA GPUs.
* **Production-Grade Architecture:** Decoupled data ingestion (`Dataset`/`DataLoader`), structural layers (`nn.TransformerEncoder`), and evaluation/training steps for clean extensibility.

## 🛠️ System Architecture
```text
┌───────────────────────┐      ┌───────────────────────────┐      ┌─────────────────────────┐
│  Tokenized Sequence   │ ───> │  15% Dynamic MLM Masking  │ ───> │   Transformer Encoder   │
│ (20 Amino Acid Vocab) │      │  (Target Tokens to -100)  │      │   (Multi-Head Attention)│
└───────────────────────┘      └───────────────────────────┘      └─────────────────────────┘
                                                                               │
                                                                               ▼
                                                                  ┌─────────────────────────┐
                                                                  │     Softmax Logits      │
                                                                  │  (Cross-Entropy Loss)   │
                                                                  └─────────────────────────┘
