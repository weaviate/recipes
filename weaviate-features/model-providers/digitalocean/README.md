# DigitalOcean Serverless Inference with Weaviate

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/model-providers/digitalocean/digitalocean_rerank.ipynb)

[`digitalocean_rerank.ipynb`](./digitalocean_rerank.ipynb) runs a full retrieve → rerank → generate pipeline using only DigitalOcean Serverless Inference:

| Step | Weaviate module | Default model |
|---|---|---|
| Embeddings | `text2vec-digitalocean` | `bge-m3` |
| Reranking | `reranker-digitalocean` | `bge-reranker-v2-m3` |
| Generation (RAG) | `generative-digitalocean` | `openai-gpt-5.4-mini` |

## 1. Get a DigitalOcean model access key

Create one in the DigitalOcean control panel under **Serverless Inference**, and export it:

```bash
export DIGITALOCEAN_APIKEY=...
```

## 2. Start Weaviate

The three DigitalOcean modules ship in the official image. `reranker-digitalocean` is the newest and needs Weaviate `v1.41.2` or later. The compose file in this folder pins `1.41.3` and enables them with `ENABLE_MODULES`.

```bash
docker compose up -d
```

## 3. Run the notebook

```bash
pip install -U weaviate-client requests jupyter
jupyter notebook digitalocean_rerank.ipynb
```

The notebook first calls DigitalOcean directly with `requests` (models, embeddings, rerank, chat) to check that your key and the three models work, then runs the same steps through Weaviate.

It passes your key to Weaviate per request in the `X-Digitalocean-Api-Key` header, so it works whether or not `DIGITALOCEAN_APIKEY` was set when the container started.

## Notes

- The rerank endpoint accepts up to 150 documents per request. Weaviate splits larger result sets into chunks automatically.
- Rerank scores are raw cross-encoder logits, so they can be negative. Only their order matters.
- List the models available to your key with:

  ```bash
  curl -s https://inference.do-ai.run/v1/models -H "Authorization: Bearer $DIGITALOCEAN_APIKEY"
  ```
