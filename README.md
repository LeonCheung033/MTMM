# Memory-Traceable Multimodal Memory for Long-Video QA

This repository contains the implementation for our ECCV 2026 submission on memory-traceable multimodal memory for long-video question answering, utilizing SiliconFlow-style optimizations.

## Project Overview

Our approach addresses the challenge of long-video QA with limited context budgets (≤32 frames + 2K tokens) by implementing a memory system that allows models to store, retrieve, and trace relevant video information with provenance tracking.

### Approaches Implemented

1. **Baseline 0 (No Memory)**: Fixed 32-frame uniform sampling directly fed to VLM (Qwen3-VL)
2. **Baseline 1 (RAG)**: Semantic retrieval-based approach using FAISS and sentence transformers
3. **Ours-Min (Advanced Memory Bank)**: SiliconFlow-optimized memory bank with compression, deduplication, and traceability

### Key Contributions

- Memory-Traceable approach that outputs answers with evidence location in memory
- SiliconFlow-style optimizations (FAISS indexing, semantic compression, temporal clustering)
- Comparison framework on LongVideoBench dataset
- Open implementation for reproducible research

## Setup

```bash
# Option 1: Automatic setup (recommended)
python setup.py

# Option 2: Manual setup
pip install -r requirements.txt

# Download LongVideoBench dataset
python download.py
```

## Model Requirements

The following models will be automatically downloaded by `setup.py`:
- Qwen/Qwen3-VL-8B-Instruct (~15GB)
- all-MiniLM-L6-v2 sentence transformer (~90MB)

## Usage

### Quick Test (Limited Samples)

```bash
# Run all approaches on a small subset (first 10 samples)
python run_experiments.py --limit 10
```

### Full Evaluation

```bash
# Run all approaches on the complete validation set
python run_experiments.py --limit 0
```

### Individual Approaches

```bash
# Baseline 0: No memory
python script/run_lvb_val_qwen3vl.py --data_root LongVideoBench --out outputs/baseline_no_memory.jsonl --num_frames 32 --limit 10

# Baseline 1: RAG approach (updated with SiliconFlow optimizations)
python script/run_lvb_val_rag_updated.py --data_root LongVideoBench --out outputs/baseline_rag.jsonl --num_frames 32 --top_k_segments 3 --limit 10

# Ours-Min: Advanced Memory bank approach
python script/run_lvb_val_memory.py --data_root LongVideoBench --out outputs/ours_minimal_memory.jsonl --num_frames 32 --top_k_memories 5 --memory_capacity 100 --limit 10
```

### Evaluation

```bash
# Evaluate predictions
python evaluation/eval_acc.py --pred outputs/baseline_no_memory.jsonl
```

## Results Structure

Each approach outputs predictions in JSONL format with the following fields:
- `qid`: Question ID
- `video`: Video identifier
- `pred`: Predicted answer
- `gt`: Ground truth answer
- `memory_trace` or `retrieved_segment_info`: Traceability information for analysis

## Repository Structure

```
MTMM/
├── setup.py                    # Automated setup with model downloads
├── download.py                 # Script to download LongVideoBench
├── run_experiments.py          # Main experimental runner
├── requirements.txt            # Dependencies
├── script/                     # Individual approach implementations
│   ├── run_lvb_val_qwen3vl.py  # Baseline 0: No memory
│   ├── run_lvb_val_rag_updated.py # Baseline 1: RAG approach (SiliconFlow optimized)
│   └── run_lvb_val_memory.py   # Ours-Min: Advanced memory bank approach
├── evaluation/                 # Evaluation utilities
│   └── eval_acc.py             # Accuracy computation
├── models/                     # Downloaded models (created automatically)
└── outputs/                    # Prediction outputs (created automatically)
```

## SiliconFlow-Style Optimizations

Our implementation incorporates several efficiency optimizations inspired by SiliconFlow principles:

- **FAISS indexing**: For fast vector similarity search in memory operations
- **Semantic compression**: Automatic removal of redundant memory items
- **Temporal clustering**: Grouping related temporal segments for better retrieval
- **Provenance tracking**: Detailed logging of which memories/retrievals influenced answers

## Memory Traceability Features

The advanced memory approach provides detailed traceability:
- Which video segments were accessed
- Temporal intervals of relevant content
- Relevance scores for each memory item
- Compression events and retention decisions

## Citation

TODO: Add citation when paper is accepted.