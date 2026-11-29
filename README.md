
# Smart MCQ Solver

A multi-stage retrieval pipeline for answering 5-option multiple-choice questions: dense retrieval, cross-encoder reranking, and zero-shot NLI scoring.

## Pipeline

```
Question → all-mpnet-base-v2 (bi-encoder)
         → FAISS top-20 retrieval
         → BAAI/bge-reranker-base (cross-encoder rerank)
         → top-5 context
         → facebook/bart-large-mnli (zero-shot scoring)
         → ranked top-3 options
```

## Results

| Approach                               | MAP@3 | Set        |
| -------------------------------------- | ----- | ---------- |
| RAG pipeline (MPNet + BGE + BART-MNLI) | 0.734 | held-out   |
| Cross-encoder only (no NLI step)       | 0.809 | train      |
| Fine-tuned BERT (LoRA)                 | 0.565 | validation |

Train-set scores are inflated by retrieval leakage — the knowledge base is built from the training answers themselves. 0.734 is the only score from a held-out set.

## Setup

```bash
uv sync
```

## Run

Streamlit demo:

```bash
uv run streamlit run APP/app.py
```

Pipeline notebook:

```bash
rag_pipeline_mpnet_bge_bart.ipynb
```

## Structure

- `APP/` — Streamlit app + prebuilt retrieval artifacts
- `data/` — train/test MCQ dataset
- `rag_pipeline_mpnet_bge_bart.ipynb` — main pipeline and evaluation
- `cross_encoder_only_pipeline.ipynb` — alternate pipeline without the NLI step
- `fine_tuned.ipynb` — supervised BERT + LoRA baseline
