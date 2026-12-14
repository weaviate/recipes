# Classification with vector search

Two ways to label objects in Weaviate, built from a search and a write with the Python client.

| Notebook | What it shows | |
|---|---|---|
| [`zero-shot-classification.ipynb`](./zero-shot-classification.ipynb) | No labeled examples: each support ticket gets the category whose meaning is nearest, saved as a cross-reference. Includes a distance threshold for "no category". | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/classification/zero-shot-classification.ipynb) |
| [`knn-classification.ipynb`](./knn-classification.ipynb) | Labeled examples vote: each news article gets the majority label of its `k` nearest labeled neighbors. Measures accuracy on held-out articles and compares values of `k`. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/classification/knn-classification.ipynb) |

Both run on [Embedded Weaviate](https://docs.weaviate.io/deploy/installation-guides/embedded) with vectors computed locally by FastEmbed, so they need no API key and no Docker.

These notebooks replace the earlier recipes for Weaviate's server-side classification API, which is not available in the v4 Python client.

## Requirements

| | Minimum |
|---|---|
| `weaviate-client` (Python) | `v4.25.0` |
| Weaviate | outputs captured on `v1.41.3` |
