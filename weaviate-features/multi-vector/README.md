# Multi-vector Embeddings

Recipes for ColBERT-style multi-vector embeddings in Weaviate.

| Recipe | What it shows | |
|---|---|---|
| [`multi-vector-colipali-rag.ipynb`](./multi-vector-colipali-rag.ipynb) | Multimodal RAG over PDF pages with ColQwen2 and Qwen2.5 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/multi-vector/multi-vector-colipali-rag.ipynb) |
| [`hfresh-muvera.ipynb`](./hfresh-muvera.ipynb) | Multi-vector search on the **HFresh** index with **MUVERA** encoding, compared with HNSW, tuning `rescore_limit`, and HFresh with a multi-vector vectorizer (Weaviate v1.41) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/multi-vector/hfresh-muvera.ipynb) |

## HFresh + MUVERA

- **Data:** 399 arXiv pages with pre-computed ColQwen2 multi-vectors from [`weaviate/arXiv-AI-papers-multi-vector`](https://huggingface.co/datasets/weaviate/arXiv-AI-papers-multi-vector). No model download is needed. Only the last section, which uses the Jina AI ColBERT vectorizer, needs an API key (`JINAAI_APIKEY`); it is skipped without one.
- **Evaluation:** snippet queries with a known source page, plus the exact MaxSim top 10 computed in NumPy.
- **Requirements:** Weaviate `v1.40` or later with `ASYNC_INDEXING=true` (the notebook sets it on Embedded Weaviate), `v1.41` or later for the vectorizer section, and `weaviate-client>=4.25.0`. Outputs were captured on `v1.41.3`.
