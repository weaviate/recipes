This repo contains examples of how to use Weaviate's vector quantization to compress vectors!

| Recipe | Quantization | |
|---|---|---|
| [`rotational-quantization-rq4.ipynb`](./rotational-quantization-rq4.ipynb) | Rotational Quantization (RQ): 8-bit, 4-bit and 4-bit centered (Weaviate v1.40), plus `rescore_factor` and centered 1-bit RQ (Weaviate v1.41), with recall measured against exact search | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/quantization/rotational-quantization-rq4.ipynb) |
| [`product-quantization/`](./product-quantization/) | Product Quantization (PQ) with Cohere and OpenAI embeddings | |
| [`ScalarQuantizationExample.ipynb`](./ScalarQuantizationExample.ipynb) | Scalar Quantization (SQ) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/quantization/ScalarQuantizationExample.ipynb) |

Learn more about Weaviate Quantization [here](https://docs.weaviate.io/weaviate/concepts/vector-quantization)!
