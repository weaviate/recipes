# Kestra + Weaviate

[Kestra](https://kestra.io) is an open-source orchestration platform where workflows are written in YAML. Its [Weaviate plugin](https://kestra.io/plugins/plugin-weaviate) has tasks to create collections, load, search and delete objects.

This recipe keeps a Weaviate collection in sync with a product catalog published as a CSV file, then shows how to search it, filter it, and keep data separate with multi-tenancy. Everything runs locally, with no API keys.

| Flow | What it does |
|---|---|
| [`product_catalog_sync`](flows/product_catalog_sync.yml) | Downloads the [product catalog](/datasets/1k_products.csv), loads it into Weaviate, and deletes products that are no longer in it. Runs every day at 6:00, or when you execute it. |
| [`product_search`](flows/product_search.yml) | Runs the same query as a keyword (BM25), vector and hybrid search, then finds products similar to the best match. |
| [`product_filters`](flows/product_filters.yml) | Narrows searches down with one filter, several filters, and nested `or` and `not` groups. |
| [`store_inventory`](flows/store_inventory.yml) | Multi-tenancy: each store's inventory is in its own tenant, and a search in one store never returns another's items. Also shows a price range filter. |

Three more flows build a [video recommendation system](#recommend-videos):

| Flow | What it does |
|---|---|
| [`video_catalog_load`](flows/video_catalog_load.yml) | Loads 6,351 trending YouTube videos from [Kestra's public datasets](https://huggingface.co/datasets/kestra/datasets). |
| [`video_watch`](flows/video_watch.yml) | Finds a video and adds it to the ones a viewer watched. |
| [`video_recommend`](flows/video_recommend.yml) | Recommends videos to a viewer. |

**Versions used:** Weaviate 1.41.0 · Kestra 2.1.0 · Kestra Weaviate plugin 2.1.0

**Author:** Duda Nogueira

## Run it

```sh
docker compose up -d
```

This starts Weaviate, a small embedding model (model2vec) and Kestra. The Kestra image is large, so the first start takes a while.

1. Open <http://localhost:8081> and log in as `admin@kestra.io` with password `Admin1234`.
2. Go to **Flows**, open `product_catalog_sync` and click **Execute**.
3. When it finishes, execute the other flows. `product_search` takes your own query. `store_inventory` has its own data, so it doesn't need the catalog.

Each flow logs its results in its `report` task. For `product_search`:

```
Results for "something to keep my feet warm at home"
BM25 (higher score is better):
  4.24 Women's Irish Setter VaprTrek Hunting Boots
  ...
Near text (lower distance is better):
  0.52 Women's Snow Sneakers, Mid Lace-Up
  ...
Hybrid (higher score is better):
  0.86 Women's Snow Sneakers, Mid Lace-Up
  ...
Similar to "Women's Snow Sneakers, Mid Lace-Up":
  0.01 Women's Snow Sneakers, Low Lace-Up
  ...
```

If a port is taken, set `WEAVIATE_HTTP_PORT`, `WEAVIATE_GRPC_PORT` or `KESTRA_PORT` before `docker compose up`. Tear everything down with `docker compose down -v`.

## How the sync works

- Each product's ID is a UUIDv5 of its URL without the query string (`.../shop/80185`). The same product always gets the same ID, so running the flow again updates it instead of duplicating it. This also merges products the catalog lists under several categories: its 1,000 rows are 886 products.
- Each run stamps the products it loads with `syncedAt`. `delete_removed` then deletes the ones with an older stamp.
- The vectors are compressed with [RQ quantization](https://docs.weaviate.io/weaviate/configuration/compression/rq-compression), which cuts their memory use about 4x.
- An empty catalog fails the flow before anything is deleted.

## Recommend videos

1. Execute `video_catalog_load` once.
2. Execute `video_watch` a few times. Enter a viewer, such as `ana`, and what the video is about, such as `baking bread`. Do the same for a second viewer.
3. Execute `video_recommend` for one of them. The `report` task logs the recommendations:

```
For ana:
  Homemade Vs. Boxed Chocolate Cake (Tasty)
  ...
Because you watched "Homemade Vs. Store-bought: Pasta":
  How to Make 29 Handmade Pasta Shapes With 4 Types of Dough | Handcrafted | Bon Appétit (Bon Appétit)
  ...
bruno has similar taste and watched:
  Pancakes Recipe | Quick and Easy Pancakes by Grandpa for Orphan Kids (Grandpa Kitchen)
  ...
```

How it works:

- Each viewer is an object that references the videos they watched. Weaviate's [`ref2vec-centroid`](https://docs.weaviate.io/weaviate/modules/ref2vec-centroid) module sets the viewer's vector to the average of those videos' vectors, and updates it each time they watch something.
- Videos close to that vector match the viewer's taste. Other viewers close to it have similar taste.
- Watching a video twice makes it count twice.
- A viewer who hasn't watched anything gets popular videos.

## Use your own Weaviate

Change `weaviate_url` in each flow. The video flows also need the `ref2vec-centroid` module. For Weaviate Cloud, also add `apiKey` to each Weaviate task, and change `vectorizer` in the `create_collection` tasks, for example to `TEXT2VEC_WEAVIATE`.

Kestra loads the flows from the `flows` folder when it starts, so run `docker compose restart kestra` after editing them.

## Upgrade from plugin 1.x

Plugin 2.x replaces GraphQL queries with structured search. [MIGRATION.md](MIGRATION.md) maps each 1.x property to its 2.x equivalent.
