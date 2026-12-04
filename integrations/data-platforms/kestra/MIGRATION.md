# Migrating from plugin-weaviate 1.x to 2.x

Plugin 2.x moves from the Weaviate Java client v5 to v6. The v6 client has no GraphQL API: searches and batch inserts go over gRPC. The biggest change is the `Query` task, which now takes structured properties instead of a GraphQL string.

Your Weaviate data does not change. Only the flows do.

## Before you upgrade

- **Weaviate 1.32 or later.** Older servers fail with an error that points you back to plugin 1.x.
- **Kestra 2.x removed `pluginDefaults`.** If you upgrade Kestra too, set `url` on each Weaviate task, as the flows in this recipe do. See [Kestra's guide](https://kestra.io/docs/migration-guide/v2.0.0/plugin-defaults-removed).
- **gRPC must be reachable** from the Kestra worker. On a self-hosted Weaviate, this is port `50051` on the same host as `url` by default; override it with `grpcHost` and `grpcPort`. On Weaviate Cloud (`*.weaviate.cloud`), it is detected automatically.

## Query: GraphQL to structured search

| 1.x GraphQL | 2.x `Query` properties |
|---|---|
| `Get { JeopardyQuestion { ... } }` | `className: JeopardyQuestion` |
| `(limit: 5)` / `(offset: 10)` | `limit: 5` / `offset: 10` |
| `{ question answer }` | `returnProperties: [question, answer]` (default: all properties) |
| `bm25: {query: "x", properties: ["question^2"]}` | `searchType: BM25`, `query: x`, `queryProperties: ["question^2"]` |
| `hybrid: {query: "x", alpha: 0.5}` | `searchType: HYBRID`, `query: x`, `alpha: 0.5` |
| `hybrid: {query: "x", vector: [...]}` | `searchType: HYBRID`, `query: x`, `vector: [...]` |
| `nearText: {concepts: ["x"], distance: 0.3}` | `searchType: NEAR_TEXT`, `query: x`, `distance: 0.3` |
| `nearVector: {vector: [...], certainty: 0.8}` | `searchType: NEAR_VECTOR`, `vector: [...]`, `certainty: 0.8` |
| `nearText` / `nearVector` with `targetVectors: ["v"]` | `targetVector: v` |
| `where: {...}` | `filters` (below) |
| `_additional { id }` | always returned as `uuid` |
| `_additional { distance certainty score explainScore creationTimeUnix lastUpdateTimeUnix }` | `returnMetadata: [DISTANCE, CERTAINTY, SCORE, EXPLAIN_SCORE, CREATION_TIME, LAST_UPDATE_TIME]` |
| `_additional { vector }` | `includeVector: true` |
| a query with no search operator | `searchType: FETCH_OBJECTS` (the default) |
| `JeopardyQuestion(tenant: "t")` | `tenant: t` |

Not supported in 2.x: `Aggregate`, `groupBy`, `generate { ... }` (generative search), `Explore`, `after` cursors, and cross-reference properties in results. For those, stay on 1.x or call the Weaviate REST API with `io.kestra.plugin.core.http.Request`.

### Example

1.x:

```yaml
- id: near_text
  type: io.kestra.plugin.weaviate.Query
  url: http://weaviate:8080
  fetchType: FETCH
  query: |
    {
      Get {
        JeopardyQuestion(nearText: {concepts: ["biology"]}, limit: 2) {
          question
          answer
          _additional { id distance }
        }
      }
    }
```

2.x:

```yaml
- id: near_text
  type: io.kestra.plugin.weaviate.Query
  url: http://weaviate:8080
  className: JeopardyQuestion
  searchType: NEAR_TEXT
  query: biology
  limit: 2
  returnProperties: [question, answer]
  returnMetadata: [DISTANCE]
  fetchType: FETCH
```

### Result rows

Rows are no longer wrapped in the class name, and metadata moves out of `_additional`:

```
1.x: {"JeopardyQuestion": {"question": "...", "_additional": {"id": "6f1c...", "distance": 0.12}}}
2.x: {"uuid": "6f1c...", "properties": {"question": "..."}, "metadata": {"distance": 0.12}}
```

Update downstream expressions accordingly:

| 1.x | 2.x |
|---|---|
| `outputs.q.rows[0].JeopardyQuestion.question` | `outputs.q.rows[0].properties.question` |
| `outputs.q.row.JeopardyQuestion._additional.id` | `outputs.q.row.uuid` |
| `outputs.q.rows[0].JeopardyQuestion._additional.distance` | `outputs.q.rows[0].metadata.distance` |
| `outputs.q.rows[0].JeopardyQuestion._additional.vector` | `outputs.q.rows[0].vector` (named vectors: `rows[0].vectors.<name>`) |

Dates are returned as RFC3339 strings, `int` properties as integers, and `number` properties as decimals. `fetchType` (`FETCH`, `FETCH_ONE`, `STORE`, `NONE`) behaves as before, and `STORE` still writes ION.

## Filters

`Query` and `Delete` accept the same filters.

The 1.x `filter` map still works: entries are combined with AND, text values use `LIKE` (so `*` wildcards work), and other values use `EQUAL`. One fix: dates now use `EQUAL` instead of `LIKE`.

For anything else, use the new `filters` list:

```yaml
filters:
  - property: category
    operator: EQUAL
    value: ANIMALS
  - property: publishedAt
    operator: GREATER_THAN
    value: "2024-01-01T00:00:00Z"
    valueType: DATE
filtersOperator: AND   # or OR
```

| GraphQL `where` | `filters` entry |
|---|---|
| `{path: ["a"], operator: Equal, valueText: "x"}` | `{property: a, operator: EQUAL, value: x}` |
| `NotEqual`, `GreaterThan`, `GreaterThanEqual`, `LessThan`, `LessThanEqual`, `Like` | `NOT_EQUAL`, `GREATER_THAN`, `GREATER_THAN_EQUAL`, `LESS_THAN`, `LESS_THAN_EQUAL`, `LIKE` |
| `ContainsAny`, `ContainsAll`, `ContainsNone` with `valueTextArray` | `CONTAINS_ANY`, `CONTAINS_ALL`, `CONTAINS_NONE` with a list `value` |
| `IsNull` with `valueBoolean: true` | `{property: a, operator: IS_NULL, value: true}` |
| `valueDate: "..."` | `valueType: DATE` |
| `{path: ["id"], ...}` | `{property: _id, ...}` |
| `{path: ["_creationTimeUnix"], ...}` | `{property: _creationTimeUnix, ...}` |
| `WithinGeoRange` | `WITHIN_GEO_RANGE` with `value: {latitude, longitude, distance}` (meters) |
| `operator: Or` over operands | `filtersOperator: OR`, or a nested `or` group |

Nested groups are entries with `and`, `or` or `not`:

```yaml
filters:
  - or:
      - property: category
        operator: EQUAL
        value: ANIMALS
      - not:
          property: answer
          operator: LIKE
          value: "*DNA*"
```

When both `filter` and `filters` are set, both must match.

## Other tasks

### BatchCreate

- Returns `insertedCount`, `failedCount` and `errors` (the first 100 rejected objects, with their index, uuid and message) instead of no output.
- **Fails if Weaviate rejects any object.** 1.x ignored rejected objects. Set `failOnError: false` to keep going and inspect `errors`.
- New: `mode` sets how objects are sent. From 2.1.0 it defaults to `AUTO`, which uses server-side batching on Weaviate 1.36 or later.
- New: `batchSize` (default 500), `uuidKey` and `vectorKey` to take the object ID and a precomputed vector from each input object, `targetVector` for named vectors, and `tenant`.

### Delete

- **Deleting every object now requires `deleteAll: true`.** In 1.x, a `Delete` with no `objectId` and no `filter` silently emptied the collection.
- `objectId` is now rendered, so `objectId: "{{ outputs.q.row.uuid }}"` works. In 1.x it was used literally.
- `objectId` cannot be combined with filters or `deleteAll`.
- Deletes more than `QUERY_MAXIMUM_RESULTS` (default 10,000) matches by repeating the request. The output adds `idsTruncated` when `ids` is capped at 10,000.

### SchemaCreate

- Each field takes one data type, as a string or a single-item list: `title: text` or `title: [text]`.
- The deprecated `string` type is created as `text`, with a warning.
- `className` is now rendered, so expressions work.
- New: `vectorizer` (`NONE`, `TEXT2VEC_MODEL2VEC`, `TEXT2VEC_TRANSFORMERS`, `TEXT2VEC_COHERE`, `TEXT2VEC_OPENAI`, `TEXT2VEC_WEAVIATE`), `vectorizerModel`, `vectorName`, `quantization`, `multiTenancy`, `invertedIndex`, `definition` (the whole collection as JSON), and `skipIfExists`.
- **1.x used the server's default vectorizer (`DEFAULT_VECTORIZER_MODULE`); 2.x defaults to `NONE`** (you provide vectors). If you relied on the server default, set `vectorizer` explicitly, as [`product_catalog_sync`](flows/product_catalog_sync.yml) does.

### Connection

`url`, `apiKey` and `headers` keep working. New: `grpcHost`, `grpcPort` and `requestTimeout`. Headers are sent on both REST and gRPC, so vectorizer keys such as `X-OpenAI-Api-Key` work for `NEAR_TEXT` and `HYBRID`.
