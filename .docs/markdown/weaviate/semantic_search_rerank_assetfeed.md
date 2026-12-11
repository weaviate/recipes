---
layout: recipe
toc: True
title: "Semantic Search and Reranking with AssetFeed"
featured: False
integration: False
agent: False
tags: ['Hybrid Search', 'Reranking', 'AssetFeed']
---
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/model-providers/assetfeed/semantic_search_rerank_assetfeed.ipynb)

# Semantic Search and Reranking with AssetFeed

In this demo, we use [AssetFeed](https://assetfeed.com/models/embeddings) embeddings to index blog posts in Weaviate, then rerank the search results with the [AssetFeed reranker](https://assetfeed.com/models/reranker).

**What you will build:**
1. A Weaviate collection with self-provided vectors from `assetfeed/assetfeed-embed-v1` (1024 dimensions).
2. Hybrid search that embeds the query with `input_type="query"` and the documents with `input_type="document"`.
3. A second stage that reranks the top results with `assetfeed/assetfeed-rerank-v1`.

AssetFeed serves embeddings through an OpenAI-compatible endpoint, so we use the `openai` Python SDK with a custom `base_url`. The reranker takes `{model, query, documents, top_n}` and returns `results` with `index` and `relevance_score`.

Create an API key at [assetfeed.com/api-keys](https://assetfeed.com/api-keys). The free plan includes 100 credits a month ([pricing](https://assetfeed.com/pricing)). Embedding and reranker requests paid for with free-plan credits may be stored for up to 24 months and used to train AssetFeed models ([inference data policy](https://assetfeed.com/inference-data-policy)).

```python
!pip install -q weaviate-client openai requests
```

```python
import os
import re

import requests
import weaviate
import weaviate.classes.config as wc
from weaviate.classes.config import Property, DataType
from weaviate.classes.data import DataObject
from openai import OpenAI
```

## Configure Credentials

```python
WCD_URL = os.environ["WEAVIATE_URL"]       # Your Weaviate Cloud cluster URL
WCD_AUTH_KEY = os.environ["WEAVIATE_AUTH"] # Your Weaviate Cloud API key
ASSETFEED_API_KEY = os.environ["ASSETFEED_API_KEY"]  # Your AssetFeed API key
```

## Connect to Weaviate

```python
client = weaviate.connect_to_weaviate_cloud(
    cluster_url=WCD_URL,
    auth_credentials=weaviate.auth.AuthApiKey(WCD_AUTH_KEY),
)

print(client.is_ready())
```

## Set Up AssetFeed

Embeddings use the OpenAI SDK with the AssetFeed base URL. One request takes up to 64 inputs, so `embed` sends larger lists in batches. `input_type` tells the model whether a text is a search query or a document; the OpenAI SDK passes it through `extra_body`.

The reranker is a plain HTTP endpoint and takes up to 100 documents per request.

```python
ASSETFEED_BASE_URL = "https://api.assetfeed.com/api/v1/models"
EMBED_MODEL = "assetfeed/assetfeed-embed-v1"
RERANK_MODEL = "assetfeed/assetfeed-rerank-v1"

assetfeed = OpenAI(api_key=ASSETFEED_API_KEY, base_url=ASSETFEED_BASE_URL)

def embed(texts, input_type):
    """Embed a list of texts with AssetFeed, 64 inputs per request."""
    vectors = []
    for i in range(0, len(texts), 64):
        response = assetfeed.embeddings.create(
            model=EMBED_MODEL,
            input=texts[i:i + 64],
            extra_body={"input_type": input_type},
        )
        vectors.extend(item.embedding for item in response.data)
    return vectors

def rerank(query, documents, top_n=3):
    """Return (index, relevance_score) pairs for the best documents."""
    response = requests.post(
        f"{ASSETFEED_BASE_URL}/rerank",
        headers={"Authorization": f"Bearer {ASSETFEED_API_KEY}"},
        json={"model": RERANK_MODEL, "query": query, "documents": documents, "top_n": top_n},
        timeout=60,
    )
    response.raise_for_status()
    return [(r["index"], r["relevance_score"]) for r in response.json()["results"]]

print(len(embed(["Weaviate is a vector database."], "document")[0]))
```

## Create a Weaviate Collection

The collection stores vectors we compute ourselves (`self_provided`), so Weaviate does not need a vectorizer module or a model key.

```python
# Note: in practice, you shouldn't rerun this cell, as it deletes your data
# in "BlogChunks", and then you need to re-import it again.

if client.collections.exists("BlogChunks"):
    client.collections.delete("BlogChunks")

client.collections.create(
    name="BlogChunks",
    vector_config=wc.Configure.Vectors.self_provided(),
    properties=[
        Property(name="content", data_type=DataType.TEXT)
    ]
)

print("Successfully created collection: BlogChunks.")
```

## Chunk and Import Data

We read Weaviate blog posts from the shared `data` folder, split them into chunks of five sentences, embed the chunks as documents and import them with their vectors.

```python
def chunk_list(lst, chunk_size):
    """Break a list into chunks of the specified size."""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]

def split_into_sentences(text):
    """Split text into sentences using regular expressions."""
    sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?&lt;=\.|\?)\s', text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]

def read_and_chunk_index_files(main_folder_path):
    """Read .md/.mdx files, split into sentences, and chunk every 5 sentences."""
    blog_chunks = []
    for file_path in os.listdir(main_folder_path):
        index_file_path = os.path.join(main_folder_path, file_path)
        if not os.path.isfile(index_file_path):
            continue
        with open(index_file_path, 'r', encoding='utf-8') as file:
            content = file.read()
            sentences = split_into_sentences(content)
            sentence_chunks = chunk_list(sentences, 5)
            blog_chunks.extend([' '.join(chunk) for chunk in sentence_chunks])
    return blog_chunks

# The data folder is shared with other model-provider notebooks
main_folder_path = '../data'
blog_chunks = read_and_chunk_index_files(main_folder_path)
print(f"Total chunks: {len(blog_chunks)}")
```

```python
blogs = client.collections.get("BlogChunks")

vectors = embed(blog_chunks, "document")
blogs.data.insert_many([
    DataObject(properties={"content": chunk}, vector=vector)
    for chunk, vector in zip(blog_chunks, vectors)
])

print(f"Inserted {len(blog_chunks)} chunks.")
```

## Hybrid Search

Hybrid search combines BM25 keyword search with vector search. We pass the query vector ourselves, embedded with `input_type="query"`.

```python
query = "What is Ref2Vec?"

query_vector = embed([query], "query")[0]
response = blogs.query.hybrid(query=query, vector=query_vector, alpha=0.5, limit=20)

candidates = [obj.properties["content"] for obj in response.objects]
for i, chunk in enumerate(candidates[:3], 1):
    print(f"--- Hybrid result {i} ---")
    print(chunk[:300])
    print()
```

## Rerank the Results

The hybrid search returns 20 candidates. The reranker reads the query and each candidate together and orders them by relevance, so the best passages end up on top.

```python
for rank, (index, score) in enumerate(rerank(query, candidates, top_n=3), 1):
    print(f"--- Reranked result {rank} (score {score:.3f}) ---")
    print(candidates[index][:300])
    print()
```

## Search and Rerank in One Call

```python
def search(query: str, top_k: int = 3, candidates: int = 20):
    """Hybrid search in Weaviate, then rerank the candidates with AssetFeed."""
    query_vector = embed([query], "query")[0]
    response = blogs.query.hybrid(query=query, vector=query_vector, alpha=0.5, limit=candidates)
    texts = [obj.properties["content"] for obj in response.objects]
    return [(texts[i], score) for i, score in rerank(query, texts, top_n=top_k)]

for q in ["How does hybrid search work in Weaviate?", "What are the use cases for Ref2Vec?"]:
    print(f"Q: {q}")
    for text, score in search(q):
        print(f"  {score:.3f}  {text[:150]}")
    print()
```

```python
client.close()
```