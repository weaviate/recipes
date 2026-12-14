# Swap an Embedding Model with Named Vectors

A recipe that changes the embedding model of a live collection **without re-creating it**: start with one named vector, add a second one for the candidate model, backfill it in the background, compare both with Recall@k on labelled questions, then drop the first.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/add-named-vector/add-named-vector.ipynb)

📓 [`add-named-vector.ipynb`](./add-named-vector.ipynb)

## What it covers

| Section | API |
|---|---|
| Collection with one named vector | `Configure.Vectors.text2vec_ollama(...)` |
| Add a second named vector | `collection.config.add_vector(...)` |
| Existing objects are not vectorized, and re-saving them does not help | `data.update`, `data.replace`, `batch` |
| Backfill in the background, embedded by Weaviate | `REVECTORIZE_CHECK_DISABLED` as a runtime override, then re-save the objects with `batch` |
| Alternative on a stock configuration | `data.delete_many` + `data.insert_many`, carrying the stored old vector over |
| Compare both models side by side | `query.near_text(target_vector=...)`, Recall@k, MRR@10 |
| Drop the first vector | `collection.config.delete_vector_index(...)` |

Adding a named vector does not fill it for objects that already exist, and re-saving an unchanged object does not call the vectorizer. The recipe switches that check off with the `revectorize_check_disabled` runtime override, re-saves the objects so Weaviate embeds them, and switches it back on. The notebook ends with a table of the alternatives and a delete + re-insert example for servers whose configuration you cannot change.

In the captured run, 1,500 abstracts were backfilled in 46 seconds while queries kept being served, and the candidate model raised Recall@10 from 0.862 to 0.905.

## Further reading

- [Migrating embedding models in-place](https://weaviate.io/blog/migrating-embeddings-in-place) (Weaviate blog): how to serve queries from the old and the new vector while a migration is still in progress, merging the two result lists with reference z-score fusion. This recipe covers the other half: how the new vector gets filled.
- [Switching vectorizers](https://docs.weaviate.io/weaviate/tutorials/vectorizer-migration) (Weaviate docs): the same migration with collection aliases and a second collection.

## Requirements

| | Minimum |
|---|---|
| Weaviate | `v1.40` (outputs captured on `v1.41.2`) |
| `weaviate-client` (Python) | `v4.24.0` |
| Ollama | with `all-minilm` and `nomic-embed-text` pulled |

## Running it

The recipe needs **no API keys**. Weaviate runs in Docker on the default ports and reaches Ollama on your machine, so run it locally rather than in Colab. Start Jupyter from this folder: the notebook edits `overrides/overrides.yaml`, which the compose file mounts into Weaviate as its runtime overrides.

```bash
docker compose up -d
ollama pull all-minilm
ollama pull nomic-embed-text

python -m venv .venv
. .venv/bin/activate
pip install "weaviate-client>=4.24.0" pandas pyarrow huggingface_hub numpy jupyter
jupyter notebook add-named-vector.ipynb
```

On Linux, add `extra_hosts: ["host.docker.internal:host-gateway"]` to the Weaviate service and make Ollama listen on all interfaces (`OLLAMA_HOST=0.0.0.0`).

## Data

[BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact): scientific abstracts and 300 test claims labelled by humans with the abstracts that support or refute them. The notebook loads 1,500 abstracts (every labelled one plus random distractors) to keep the run under two minutes; set `N_DOCS = None` for all 5,183.
