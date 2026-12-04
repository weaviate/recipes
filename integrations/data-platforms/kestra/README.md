# Kestra + Weaviate

[Kestra](https://kestra.io) is an open-source orchestration platform where workflows are written in YAML. Its [Weaviate plugin](https://kestra.io/plugins/plugin-weaviate) has tasks to create collections, load, search and delete objects.

This recipe keeps a Weaviate collection in sync with a product catalog published as a CSV file, then searches it. Everything runs locally, with no API keys.

| Flow | What it does |
|---|---|
| [`product_catalog_sync`](flows/product_catalog_sync.yml) | Downloads the [1,000-product catalog](/datasets/1k_products.csv), loads it into Weaviate, and deletes products that are no longer in it. Runs every day at 6:00, or when you execute it. |
| [`product_search`](flows/product_search.yml) | Runs a hybrid search over the products and logs the results. |

**Versions used:** Weaviate 1.39.7 · Kestra 2.1.0 · Kestra Weaviate plugin 2.1.0

**Author:** Duda Nogueira

## Run it

```sh
docker compose up -d
```

This starts Weaviate, a small embedding model (model2vec) and Kestra. The Kestra image is large, so the first start takes a while.

1. Open <http://localhost:8081> and log in as `admin@kestra.io` with password `Admin1234`.
2. Go to **Flows**, open `product_catalog_sync` and click **Execute**.
3. When it finishes, execute `product_search` with a query of your own. The results are in the logs of the `report` task:

```
Results for "something to keep my feet warm at home":
  0.85 Women's Snow Sneakers, Mid Lace-Up
  0.85 Women's Snow Sneakers, Low Lace-Up
  0.83 Thermacell Heated Insoles
  ...
```

If a port is taken, set `WEAVIATE_HTTP_PORT`, `WEAVIATE_GRPC_PORT` or `KESTRA_PORT` before `docker compose up`. Tear everything down with `docker compose down -v`.

## How the sync works

- Each product's ID is derived from its URL, so running the flow again updates products instead of duplicating them.
- Each run stamps the products it loads with `syncedAt`. `delete_removed` then deletes the ones with an older stamp.
- An empty catalog fails the flow before anything is deleted.

## Use your own Weaviate

Change `weaviate_url` in both flows. For Weaviate Cloud, also add `apiKey` to each Weaviate task, and change `vectorizer` in `create_collection`, for example to `TEXT2VEC_WEAVIATE`.

Kestra loads the flows from the `flows` folder when it starts, so run `docker compose restart kestra` after editing them.

## Upgrade from plugin 1.x

Plugin 2.x replaces GraphQL queries with structured search. [MIGRATION.md](MIGRATION.md) maps each 1.x property to its 2.x equivalent.
