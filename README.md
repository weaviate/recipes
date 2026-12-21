# Welcome to Weaviate Recipes 💚

![Weaviate logo](.github/Weaviate.png)

This repository covers end-to-end examples of the various features and integrations with [Weaviate](https://www.weaviate.io).

| Category | Description |
| -------------|---------|
| [Datasets](./datasets) | Ready to use datasets to ingest data into your Weaviate cluster |
| [Integrations](./integrations)| Notebooks showing you how to use Weaviate plus another technology |
| [Weaviate Features](./weaviate-features) | Notebooks covering vector, hybrid and generative search, reranking, multi-tenancy, and more |
| [Query Agent](./query-agent) | Notebooks showing you how to build with Weaviate's Query Agent |
| [Use Cases](./use-cases) | End-to-end applications built on Weaviate, measured on real data, such as [ecommerce search](./use-cases/ecommerce-search) |


## Integrations 🌐
Check out Weaviate's [Integrations Documentation](https://weaviate.io/developers/integrations)!

| Category | Recipes |
|----------|---------|
| [Cloud Hyperscalers](./integrations/cloud-hyperscalers) | [AWS](./integrations/cloud-hyperscalers/aws), [Azure](./integrations/cloud-hyperscalers/azure), [Google](./integrations/cloud-hyperscalers/google), [NVIDIA](./integrations/cloud-hyperscalers/nvidia) |
| [Compute Infrastructure](./integrations/compute-infrastructure) | [Modal](./integrations/compute-infrastructure/modal), [Replicate](./integrations/compute-infrastructure/replicate-llama2) |
| [LLM and Agent Frameworks](./integrations/llm-agent-frameworks) | [Agno](./integrations/llm-agent-frameworks/agno), [Composio](./integrations/llm-agent-frameworks/function-calling/composio), [CrewAI](./integrations/llm-agent-frameworks/crewai), [DSPy](./integrations/llm-agent-frameworks/dspy), [Dynamiq](./integrations/llm-agent-frameworks/dynamiq), [Haystack](./integrations/llm-agent-frameworks/haystack), [LangChain](./integrations/llm-agent-frameworks/langchain), [Letta](./integrations/llm-agent-frameworks/letta), [LlamaIndex](./integrations/llm-agent-frameworks/llamaindex), [Mem0](./integrations/llm-agent-frameworks/mem0), [Modaic](./integrations/llm-agent-frameworks/modaic), [n8n](./integrations/llm-agent-frameworks/n8n), [Ollama](./integrations/llm-agent-frameworks/function-calling/ollama), [Pydantic](./integrations/llm-agent-frameworks/pydantic), [Semantic Kernel](./integrations/llm-agent-frameworks/semantic-kernel), [smolagents](./integrations/llm-agent-frameworks/function-calling/hugging-face-smolagents), [Function calling by provider](./integrations/llm-agent-frameworks/function-calling), [Decision models](./integrations/llm-agent-frameworks/decision-models), [Agentic RAG benchmark](./integrations/llm-agent-frameworks/agentic-rag-benchmark) |
| [Data Platforms](./integrations/data-platforms) | [Airbyte](./integrations/data-platforms/airbyte), [Aryn](./integrations/data-platforms/aryn), [Astronomer](./integrations/data-platforms/astronomer), Boomi, [Box](./integrations/data-platforms/box), [Cardinal](./integrations/data-platforms/cardinal), [Chonkie](./integrations/data-platforms/chonkie), [Confluent](./integrations/data-platforms/confluent-cloud), [Context Data](./integrations/data-platforms/context-data), [Contextual AI](./integrations/data-platforms/contextual-ai), [Databricks](./integrations/data-platforms/databricks), [DeepFace](./integrations/data-platforms/deepface), [Firecrawl](./integrations/data-platforms/web-search/firecrawl), [Hugging Face](./integrations/data-platforms/huggingface), [IBM (Docling)](./integrations/data-platforms/ibm/docling), [Kestra](./integrations/data-platforms/kestra), [Parallel](./integrations/data-platforms/web-search/parallel), [Spark](./integrations/data-platforms/spark), [Unstructured](./integrations/data-platforms/unstructured) |
| [Operations](./integrations/operations) | [AIMon](./integrations/operations/aimon), [Apple (Embedding Atlas)](./integrations/operations/apple), [Arize](./integrations/operations/arize), [Cleanlab](./integrations/operations/cleanlab), [Comet](./integrations/operations/comet), [DeepEval](./integrations/operations/deepeval), [Langtrace](./integrations/operations/langtrace), [LangWatch](./integrations/operations/langwatch), [Nomic](./integrations/operations/nomic), [Patronus AI](./integrations/operations/patronus), [Ragas](./integrations/operations/ragas), [TruLens](./integrations/operations/trulens), [Weights & Biases](./integrations/operations/weights_and_biases) |


## Weaviate Features 🔧

| Feature | Description |
|---------|-------------|
| [Model Providers](./weaviate-features/model-providers) | Use Weaviate's `nearText`, `hybrid`, and `.generate` operator with various model providers (see the list below) |
| [Filters](./weaviate-features/filters) | Narrow down your search results by adding filters to your queries |
| [Filter Strategies](./weaviate-features/filter-strategies) | Compare the HNSW filter strategies (sweeping, ACORN, PathSeer) and the flat-search cutoff on recall and latency |
| [Search REST API](./weaviate-features/search-rest-api) | Call bm25, near-text, near-vector, near-object, hybrid and aggregate over plain HTTP |
| [Boost](./weaviate-features/boost) | Re-rank vector or keyword search results with filters, decay functions and property values, without excluding results |
| [Reranking](./weaviate-features/reranking) | Add reranking to your pipeline to improve search results (broken out by model provider, plus decision models) |
| [Media Search](./weaviate-features/media-search) | Use Weaviate's `nearImage` and `nearVideo` operator to search using images and videos |
| [Classification](./weaviate-features/classification) | Classify objects with vector search: zero-shot against a list of labels, and kNN with labeled examples |
| [Multi-Tenancy](./weaviate-features/multi-tenancy) | Store tenants on separate shards for complete data isolation |
| [Multi-Vector Embeddings](./weaviate-features/multi-vector) | Use Weaviate with powerful ColBERT-style embeddings to improve search results |
| [HFresh + MUVERA](./weaviate-features/multi-vector/hfresh-muvera.ipynb) | Multi-vector search on the disk-based HFresh index with MUVERA encoding |
| [Add a Named Vector](./weaviate-features/add-named-vector) | Swap embedding models in place: add a second named vector, backfill it, compare Recall@k, drop the first |
| [Drop Vector Index](./weaviate-features/drop-vector-index) | Drop the index of a named vector you no longer use and reclaim its disk space |
| [Quantization](./weaviate-features/quantization) | Compress vectors and reduce memory use: [Product Quantization](./weaviate-features/quantization/product-quantization), [Scalar Quantization](./weaviate-features/quantization/ScalarQuantizationExample.ipynb), and [Rotational Quantization](./weaviate-features/quantization/rotational-quantization-rq4.ipynb) with 4-bit RQ and centering |
| [Batch Import](./weaviate-features/batch) | Import data with [server-side batching](./weaviate-features/batch/server-side-batching) and [retry failed objects](./weaviate-features/batch/ingest-retry) |
| [Backup](./weaviate-features/backup) | Back up and restore collections, including incremental backups |
| [RBAC](./weaviate-features/rbac) | Control access with roles, permissions and database users |
| [Replica Movement](./weaviate-features/replica-movement) | Scale a cluster up and down by moving shard replicas between nodes |
| [Time to Live](./weaviate-features/ttl) | Expire and delete objects automatically after a set time |
| [Evaluation](./weaviate-features/evaluation) | Evaluate your search system |
| [Services Research](./weaviate-features/services-research) | Contextual retrieval, contextual document embeddings and late chunking |

**Model providers:** [Anthropic](./weaviate-features/model-providers/anthropic), [AWS](./weaviate-features/model-providers/aws), [Azure OpenAI](./weaviate-features/model-providers/azure-openai), [Cohere](./weaviate-features/model-providers/cohere), [Contextual AI](./weaviate-features/model-providers/contextual), [Databricks](./weaviate-features/model-providers/databricks), [DigitalOcean](./weaviate-features/model-providers/digitalocean), [DeepSeek](./weaviate-features/model-providers/deepseek), [FriendliAI](./weaviate-features/model-providers/friendliai), [Google](./weaviate-features/model-providers/google), [Hugging Face](./weaviate-features/model-providers/huggingface), [LightOn](./weaviate-features/model-providers/lighton), [Meta](./weaviate-features/model-providers/meta), [MiniMax](./weaviate-features/model-providers/minimax), [Mistral](./weaviate-features/model-providers/mistral), [Nomic](./weaviate-features/model-providers/nomic-ai), [NVIDIA](./weaviate-features/model-providers/nvidia), [Ollama](./weaviate-features/model-providers/ollama), [OpenAI](./weaviate-features/model-providers/openai), [Snowflake](./weaviate-features/model-providers/snowflake), [Transformers](./weaviate-features/model-providers/transformers), [Voyage AI](./weaviate-features/model-providers/voyage), [Weaviate Embeddings](./weaviate-features/model-providers/weaviate), [xAI](./weaviate-features/model-providers/xai)

**Reranking:** [Cohere](./weaviate-features/reranking/cohere-ranking), [Contextual AI](./weaviate-features/reranking/contextual-reranking), [Decision models](./weaviate-features/reranking/decision-models), [OpenAI](./weaviate-features/reranking/openai-ranking), [Voyage AI](./weaviate-features/reranking/voyageai-ranking)

## Query Agent 🔍
| Mode | Description |
|---------|-------------|
| [Ask](./query-agent/query-agent-get-started.ipynb) | Transforms your query into actionable searches or aggregations, and then provides a final answer to the question  |
| [Search](./query-agent/search-mode-get-started.ipynb) | Transforms your query into actionable searches and returns the matching Weaviate objects directly |
| Suggest Queries |  Suggest queries based on the data in your collection |

The Query Agent is also used from agent frameworks: see the [Query Agent README](./query-agent/README.md) for the full list.

## Add a recipe to the Weaviate docs

Recipes with `docs = "page"` in `.docs/index.toml` are published as pages in the [Weaviate docs](https://docs.weaviate.io/weaviate/recipes), generated from the notebook. See [CONTRIBUTING.md](./CONTRIBUTING.md) for the recipe contract and how to ship a recipe in one PR.

## Feedback ❓
Please note this is an ongoing project, and updates will be made frequently. If you have a feature you would like to see, please create a GitHub issue or feel free to contribute one yourself!
