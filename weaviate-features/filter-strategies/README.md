# Filter Strategies: Sweeping, ACORN and PathSeer

A recipe that compares the three **HNSW filter strategies** on the same filtered vector searches, measuring recall@10 and latency, and shows how the **flat-search cutoff** decides when the strategy matters at all.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/filter-strategies/filter-strategies.ipynb)

📓 [`filter-strategies.ipynb`](./filter-strategies.ipynb)

## What it covers

| Section | API |
|---|---|
| Collection with filterable properties and self-provided vectors | `Configure.Vectors.self_provided(...)`, `Configure.VectorIndex.hnsw(...)` |
| Switch the strategy on a live collection, no reindexing | `collection.config.update(...)` with `Reconfigure.VectorIndex.hnsw(filter_strategy=...)` |
| All strategies with the default cutoff | `VectorFilterStrategy.SWEEPING`, `.ACORN`, `.PATHSEER` |
| All strategies with flat search off | `flat_search_cutoff=0` |
| A tuned combination | `pathseer` with `flat_search_cutoff=5000` |

## What the captured run shows

On 122,687 objects, with filters matching from 44 objects to 90% of the collection:

- **Default cutoff (40,000):** all three strategies give the same results, because filters matching fewer objects are answered by flat search.
- **Flat search off, narrow filters:** `sweeping` keeps full recall but takes up to about 120 ms; `acorn` stays near 1 ms but its recall drops to between 0.86 and 0.95; `pathseer` keeps recall at 0.997 or better and is 1.3 to 3 times faster than `sweeping` on average.
- **Wide filters (half the collection or more):** the three are equivalent.
- **Tuned:** `pathseer` with the cutoff at 5,000 answered a filter matching 23% of the collection in about 1.3 ms, against about 10 ms with the defaults.

This is a small collection measured from the client on one machine. Differences grow with collection size, so repeat it on your own data.

## Requirements

| | Minimum |
|---|---|
| Weaviate | `v1.40` for `pathseer` (outputs captured on `v1.41.2`) |
| `weaviate-client` (Python) | `v4.25.0` |

## Running it

The recipe needs **no API keys**: the vectors are pre-computed. It runs [Embedded Weaviate](https://docs.weaviate.io/deploy/installation-guides/embedded), so it also runs in Colab. It downloads about 410 MB and takes about three minutes.

```bash
python -m venv .venv
. .venv/bin/activate
pip install "weaviate-client>=4.25.0" huggingface_hub numpy pandas matplotlib jupyter
jupyter notebook filter-strategies.ipynb
```

## Data

The **Arxiv** set from [`lizhiyuell/filtered_ANNS_dataset`](https://huggingface.co/datasets/lizhiyuell/filtered_ANNS_dataset): 122,687 paper embeddings (768 dimensions) with a date bucket and labels, 10,000 queries with their filters, and the true top-10 neighbours. It is the benchmark published with:

> Zhiyue Li, Guangyan Zhang, Ruochun Jin, Bojun Li, Xiaoguang Ren, Wenjing Yang. *PathSeer: Adaptive Neighbor Handling for Efficient Filtered ANN Search.* Proc. ACM Manag. Data 4(3), SIGMOD 2026. https://doi.org/10.1145/3802098
