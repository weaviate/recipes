---
layout: recipe
toc: True
title: "Private Security RAG with Nodecode Cyber v1"
featured: False
integration: True
agent: False
tags: ['Generative Search', 'RAG', 'Cybersecurity', 'Nodecode', 'Integration']
---
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/weaviate-features/model-providers/nodecode/rag_nodecode_cyber_v1.ipynb)

# Private Security RAG & Generative Search with Nodecode Cyber v1

This recipe shows how to pair **Weaviate** with **[Nodecode Cyber v1](https://nodecode.ai/cyber)** (`nodecode-cyber-v1`), an OpenAI-compatible generative model API built for cybersecurity analysis and private coding RAG with architectural zero data retention (memory-only processing, zero prompt logging).

**What this notebook covers:**
1. Connecting Weaviate's native `generative-openai` module directly to `https://api.nodecode.ai` (`base_url`) with zero extra wrapper code.
2. Indexing a collection of security advisories and running both `single_prompt` and `grouped_task` generative queries inside Weaviate.
3. Running a retrieve-then-generate RAG pipeline using Weaviate search + the official `openai` Python SDK pointed at `https://api.nodecode.ai/v1`.

**Prerequisites:**
- A running Weaviate instance with `generative-openai` enabled (for example, local Docker: `docker run -d -p 8080:8080 -p 50051:50051 -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true -e ENABLE_MODULES=generative-openai cr.weaviate.io/semitechnologies/weaviate:1.33.0`).
- A Nodecode API key (`NODECODE_API_KEY`) from [nodecode.ai](https://nodecode.ai/cyber).

## 1. Install dependencies

```python
# !pip install -q weaviate-client openai
import os
import weaviate
import weaviate.classes.config as wc
from openai import OpenAI

print('weaviate-client version:', weaviate.__version__)
```

Python output:
```text
weaviate-client version: 4.25.1
```
## 2. Configure credentials and connect to Weaviate

Weaviate's `generative-openai` module reads the provider key from the `X-OpenAI-Api-Key` request header and appends `/v1/chat/completions` to the configured `base_url` (`https://api.nodecode.ai`).

```python
NODECODE_API_KEY = os.environ["NODECODE_API_KEY"]
NODECODE_MODEL = "nodecode-cyber-v1"
WEAVIATE_HOST = os.environ.get("WEAVIATE_HOST", "127.0.0.1")
WEAVIATE_PORT = int(os.environ.get("WEAVIATE_PORT", "8080"))
WEAVIATE_GRPC_PORT = int(os.environ.get("WEAVIATE_GRPC_PORT", "50051"))

client = weaviate.connect_to_local(
    host=WEAVIATE_HOST,
    port=WEAVIATE_PORT,
    grpc_port=WEAVIATE_GRPC_PORT,
    headers={"X-OpenAI-Api-Key": NODECODE_API_KEY},
)

print("Weaviate ready:", client.is_ready(), "| server:", client.get_meta().get("version"))
```

Python output:
```text
Weaviate ready: True | server: 1.33.0
```
## 3. Create a collection configured with Nodecode Cyber v1

Configure `Configure.Generative.openai(...)` with `model="nodecode-cyber-v1"` and `base_url="https://api.nodecode.ai"`. To also run dense/hybrid vector search, swap `Configure.Vectors.self_provided()` for your preferred Weaviate vectorizer (such as `text2vec_weaviate`).

```python
COLLECTION_NAME = "SecurityAdvisories"

if client.collections.exists(COLLECTION_NAME):
    client.collections.delete(COLLECTION_NAME)

advisories = client.collections.create(
    name=COLLECTION_NAME,
    vector_config=wc.Configure.Vectors.self_provided(),
    generative_config=wc.Configure.Generative.openai(
        model=NODECODE_MODEL,
        base_url="https://api.nodecode.ai",
    ),
    properties=[
        wc.Property(name="advisory_id", data_type=wc.DataType.TEXT),
        wc.Property(name="component", data_type=wc.DataType.TEXT),
        wc.Property(name="severity", data_type=wc.DataType.TEXT),
        wc.Property(name="cwe", data_type=wc.DataType.TEXT),
        wc.Property(name="summary", data_type=wc.DataType.TEXT),
        wc.Property(name="remediation", data_type=wc.DataType.TEXT),
    ],
)

print("Created collection:", advisories.name)
```

Python output:
```text
Created collection: SecurityAdvisories
```
## 4. Ingest sample security advisories

```python
SAMPLE_ADVISORIES = [
    {
        "advisory_id": "ADV-2026-001",
        "component": "edge-gateway",
        "severity": "Critical",
        "cwe": "CWE-918",
        "summary": "Unauthenticated SSRF via unchecked X-Forwarded-Host header lets callers probe internal metadata endpoints.",
        "remediation": "Validate Host and X-Forwarded-Host against an explicit allowlist and block link-local CIDRs (169.254.0.0/16).",
    },
    {
        "advisory_id": "ADV-2026-002",
        "component": "auth-service",
        "severity": "High",
        "cwe": "CWE-347",
        "summary": "JWT verification falls back to unsigned alg=none tokens when JWKS key lookup misses during key rotation.",
        "remediation": "Pin allowed signature algorithms explicitly (EdDSA or RS256) and fail closed whenever a KID is missing.",
    },
    {
        "advisory_id": "ADV-2026-003",
        "component": "billing-export",
        "severity": "High",
        "cwe": "CWE-89",
        "summary": "Dynamic ORDER BY clause in CSV invoice export interpolates the sort query parameter without allowlist checks.",
        "remediation": "Map requested sort keys through a static dictionary of column identifiers and bind all filter values as parameters.",
    },
    {
        "advisory_id": "ADV-2026-004",
        "component": "ci-runner",
        "severity": "Critical",
        "cwe": "CWE-250",
        "summary": "Ephemeral build pods mount the host Docker socket directly, allowing untrusted pull-request jobs to escape to the host.",
        "remediation": "Remove /var/run/docker.sock mounts and run rootless BuildKit or isolated microVMs per job.",
    },
    {
        "advisory_id": "ADV-2026-005",
        "component": "cache-proxy",
        "severity": "Medium",
        "cwe": "CWE-200",
        "summary": "Shared response cache omits tenant identifier from the cache key on authenticated GET /v1/reports endpoints.",
        "remediation": "Include the authenticated tenant ID in the cache key or send Cache-Control: private, no-store on tenant responses.",
    },
    {
        "advisory_id": "ADV-2026-006",
        "component": "webhook-worker",
        "severity": "High",
        "cwe": "CWE-918",
        "summary": "Outbound webhook delivery follows HTTP 302 redirects into RFC 1918 private networks after initial DNS validation.",
        "remediation": "Resolve and validate the destination IP on every redirect hop at connect time and reject private or loopback ranges.",
    },
]

result = advisories.data.insert_many(SAMPLE_ADVISORIES)
print(f"Inserted {len(SAMPLE_ADVISORIES)} advisories (errors: {result.has_errors})")
```

Python output:
```text
Inserted 6 advisories (errors: False)
```
## 5. Native Weaviate Generative Search (`single_prompt` and `grouped_task`)

Weaviate runs retrieval and sends the retrieved objects directly to `https://api.nodecode.ai/v1/chat/completions` using `nodecode-cyber-v1`.

```python
# Per-object generation: turn each matching advisory into a concise Jira-ready remediation line
single_res = advisories.generate.bm25(
    query="SSRF redirect metadata private network",
    limit=2,
    single_prompt=(
        "Write one concise engineering remediation action for {advisory_id} "
        "({severity}, {component}, {cwe}): {summary} Recommended fix: {remediation}"
    ),
)

for obj in single_res.objects:
    print(f"[{obj.properties['advisory_id']} | {obj.properties['component']}]")
    print(obj.generative.text.strip())
    print()
```

Python output:
```text
[ADV-2026-006 | webhook-worker]
In webhook-worker, disable automatic redirect following and, for every redirect hop, resolve and validate the destination IP immediately before connect, rejecting RFC 1918, loopback, link-local, and other private ranges at the socket-connect layer to prevent DNS-rebinding/TOCTOU bypass.

[ADV-2026-001 | edge-gateway]
Implement strict allowlist validation of `Host` and `X-Forwarded-Host` in edge-gateway request handling, reject non-allowlisted values, and block egress to link-local CIDR `169.254.0.0/16` to prevent SSRF to metadata endpoints.
```
```python
# Grouped generation: synthesize a prioritized remediation plan across retrieved findings
grouped_res = advisories.generate.bm25(
    query="Critical auth SSRF container escape",
    limit=3,
    grouped_task=(
        "Rank these security advisories by operational urgency and write a concise "
        "3-bullet remediation checklist for the platform team."
    ),
)

print("Retrieved:", [o.properties["advisory_id"] for o in grouped_res.objects])
print()
print(grouped_res.generative.text.strip())
```

Python output:
```text
Retrieved: ['ADV-2026-001', 'ADV-2026-004', 'ADV-2026-002']

**Operational urgency ranking**
1. **ADV-2026-001 - edge-gateway SSRF (Critical):** unauthenticated, edge-exposed, direct path to internal metadata endpoints; mitigate first.
2. **ADV-2026-004 - ci-runner host escape (Critical):** Docker socket exposure enables host compromise from untrusted PR jobs; urgent especially for shared/public runners.
3. **ADV-2026-002 - auth-service JWT alg=none fallback (High):** severe auth-bypass risk, but conditional on JWKS rotation lookup misses; fix before next key rotation. Escalate if rotation is active now.

**3-bullet remediation checklist**
- **Edge gateway:** enforce strict Host / X-Forwarded-Host allowlists, block `169.254.0.0/16`, and verify unauthenticated SSRF probes fail.
- **CI runners:** remove `/var/run/docker.sock` mounts, migrate jobs to rootless BuildKit or isolated microVMs, then rebuild/audit runners and rotate exposed credentials.
- **Auth service:** explicitly allow only EdDSA/RS256, reject `alg=none` and missing KIDs, and test JWKS rotation failure paths before production rollout.
```
## 6. Retrieve-then-Generate RAG with the OpenAI Python SDK

If you prefer managing prompts, system instructions, or streaming directly in Python (or are connecting to a Weaviate cluster without `generative-openai` enabled), retrieve context with Weaviate and pass it to `OpenAI(base_url="https://api.nodecode.ai/v1")`. Keeping the system prompt stable across queries enables server-side prefix caching on repeated RAG loops.

```python
nodecode_client = OpenAI(
    api_key=NODECODE_API_KEY,
    base_url="https://api.nodecode.ai/v1",
)

SYSTEM_PROMPT = (
    "You are a senior application security engineer. Answer strictly from the "
    "retrieved advisories, cite each advisory_id, and state concrete fixes."
)

def triage_query(question: str, limit: int = 3) -> str:
    hits = advisories.query.bm25(query=question, limit=limit)
    context_blocks = [
        f"{o.properties['advisory_id']} ({o.properties['severity']}, {o.properties['component']}, {o.properties['cwe']}): "
        f"{o.properties['summary']} Fix: {o.properties['remediation']}"
        for o in hits.objects
    ]
    user_prompt = (
        "Retrieved advisories:\n"
        + "\n".join(context_blocks)
        + f"\n\nQuestion: {question}"
    )
    completion = nodecode_client.chat.completions.create(
        model=NODECODE_MODEL,
        temperature=0.0,
        max_tokens=800,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return completion.choices[0].message.content.strip()

print(triage_query("How do we eliminate SSRF and authentication bypass risks across edge and auth services?"))
```

Python output:
```text
Apply both service-specific controls:

- **Edge gateway (SSRF):** Per **ADV-2026-001**, validate both `Host` and `X-Forwarded-Host` against an explicit allowlist, and block link-local CIDRs including `169.254.0.0/16`. This closes the unauthenticated SSRF path that lets callers probe internal metadata endpoints via an unchecked `X-Forwarded-Host` header.

- **Auth service (authentication bypass):** Per **ADV-2026-002**, pin allowed JWT signature algorithms explicitly to `EdDSA` or `RS256`, and fail closed whenever a `KID` is missing. This prevents fallback to unsigned `alg=none` tokens when JWKS key lookup misses during key rotation.

Together, these fixes address the SSRF risk in the edge gateway (**ADV-2026-001**) and the JWT authentication bypass risk in the auth service (**ADV-2026-002**).
```
## 7. Clean up

```python
client.close()
print("Weaviate client closed.")
```

Python output:
```text
Weaviate client closed.
```