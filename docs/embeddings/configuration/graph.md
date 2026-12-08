# Graph

Enable graph storage via the `graph` parameter. This component requires the [graph](../../../install/#graph) extras package.

When enabled, a graph network is built using the embeddings index. Graph nodes are synced with each embeddings index operation (index/upsert/delete). Graph edges are created using the embeddings index upon completion of each index/upsert/delete embeddings index call.

## backend
```yaml
backend: networkx|rdbms|hydradb|custom
```

Sets the graph backend. Defaults to `networkx`.

Add custom graph storage engines via setting this parameter to the fully resolvable class string.

The `rdbms` backend has the following additional settings.

### rdbms
```yaml
url: database url connection string, alternatively can be set via the
     GRAPH_URL environment variable
schema: database schema to store graph - defaults to being
        determined by the database
nodes: table to store node data, defaults to `nodes`
edges: table to store edge data, defaults to `edges`
```

The `hydradb` backend stores the same graph in [HydraDB](https://github.com/hydra-db/hydradb) over Bolt. Algorithms still run on the in-memory NetworkX copy. Node and edge attributes other than the edge weight are JSON-encoded. A local instance:

```bash
mkdir -p .hydradb/store
printf '%s\n' 'local-development-token-32-bytes' > .hydradb/auth-token
chmod 600 .hydradb/auth-token

docker run -d --name hydradb \
  -p 127.0.0.1:7687:7687 -p 127.0.0.1:8443:8443 -p 127.0.0.1:9090:9090 \
  -v "$PWD/.hydradb/store:/data" \
  -v "$PWD/.hydradb/auth-token:/run/secrets/auth-token:ro" \
  -e CLOUD_PROVIDER=local -e LOCAL_PATH=/data \
  -e GRAPH_NAMESPACE=default -e GRAPH_ID=default \
  -e GRAPH_CELL_ID=cell-0 -e GRAPH_CELLS=cell-0 -e GRAPH_NODE_ID=node-0 \
  -e GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:7687 \
  -e GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:7687 \
  -e GRAPH_AUTH_TOKEN_FILE=/run/secrets/auth-token -e GRAPH_ALLOW_PLAINTEXT=true \
  ghcr.io/hydra-db/hydradb:latest

curl -fsS http://127.0.0.1:9090/readyz && echo READY
```

On Linux, `chown` the store and token to uid `10001` before starting the container. Bolt uses any username and the token as the password.

### hydradb
```yaml
url: Bolt URL, defaults to bolt://localhost:7687, alternatively can be set via
     the GRAPH_URL environment variable
token: Bolt password, alternatively can be set via the GRAPH_TOKEN environment variable
graph: HydraDB graph id, which is the Bolt database name, defaults to `default`
namespace: namespace for this graph inside the HydraDB graph, defaults to `txtai`
batch: rows per write, defaults to 1024 and cannot exceed 1024
```

## batchsize
```yaml
batchsize: int
```

Batch query size, used to query embeddings index - defaults to 256.

## limit
```yaml
limit: int
```

Maximum number of results to return per embeddings query - defaults to 15.

## minscore
```yaml
minscore: float
```

Minimum score required to consider embeddings query matches - defaults to 0.1.

## approximate
```yaml
approximate: boolean
```

When true, queries only run for nodes without edges - defaults to true.

## topics
```yaml
topics:
    algorithm: community detection algorithm (string), options are
               louvain (default), greedy, lpa
    level: controls number of topics (string), options are best (default) or first
    resolution: controls number of topics (int), larger values create more
                topics (int), defaults to 100
    labels: scoring index method used to build topic labels (string)
            options are bm25 (default), tfidf, sif
    terms: number of frequent terms to use for topic labels (int), defaults to 4
    stopwords: optional list of stop words to exclude from topic labels
    categories: optional list of categories used to group topics, allows
                granular topics with broad categories grouping topics
```

Enables topic modeling. Defaults are tuned so that in most cases these values don't need to be changed (except for categories). These parameters are available for advanced use cases where one wants full control over the community detection process.

## copyattributes
```yaml
copyattributes: boolean|list
```

Copy these attributes from input dictionaries in the `insert` method. If this is set to `True`, all attributes are copied. Otherwise, only the
attributes specified in this list are copied to the graph as attributes.
