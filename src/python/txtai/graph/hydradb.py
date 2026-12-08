"""
HydraDB module
"""

import hashlib
import json
import os

# Conditional import
try:
    from neo4j import GraphDatabase

    HYDRADB = True
except ImportError:
    HYDRADB = False

from .networkx import NetworkX

# HydraDB 0.5.0 queries. Relationship ids are not readable (RETURN r.id is rejected),
# so edge ids are recomputed from the endpoints. UNWIND MATCH ... RETURN is rejected
# unless it is a one-hop relationship batch, so id lookups are one MATCH each.
NODE_READ = "MATCH (n:TxtaiNode {namespace: $namespace}) RETURN n.node AS node, n.attrs AS attrs ORDER BY node SKIP $skip LIMIT $limit"
EDGE_READ = (
    "MATCH (s:TxtaiNode {namespace: $namespace})-[r:TXTAI_EDGE]->(t:TxtaiNode) "
    "RETURN s.node AS source, t.node AS target, r.weight AS weight, r.attrs AS attrs "
    "ORDER BY source, target SKIP $skip LIMIT $limit"
)
META_READ = "MATCH (n:TxtaiGraph {namespace: $namespace}) RETURN n.topics AS topics, n.categories AS categories"
NODE_UPSERT = "UNWIND $rows AS row MERGE (n {id: row.vertex}) SET n:TxtaiNode, n.namespace = row.namespace, n.node = row.node, n.attrs = row.attrs"
EDGE_UPSERT = (
    "UNWIND $rows AS row MATCH (s:TxtaiNode {id: row.source}), (d:TxtaiNode {id: row.target}) "
    "MERGE (s)-[r:TXTAI_EDGE {id: row.edge}]->(d) SET r.weight = row.weight, r.attrs = row.attrs"
)
META_UPSERT = (
    "UNWIND $rows AS row MERGE (n {id: row.vertex}) "
    "SET n:TxtaiGraph, n.namespace = row.namespace, n.topics = row.topics, n.categories = row.categories"
)
DELETE_NODES = "UNWIND $rows AS row MATCH (n {id: row.vertex}) DETACH DELETE n"
DELETE_EDGES = "UNWIND $rows AS row MATCH ()-[r:TXTAI_EDGE {id: row.edge}]->() DELETE r"
COLLISION = "MATCH (n {id: $vertex}) RETURN n.id AS vertex, n.namespace AS namespace, n.node AS node"


class HydraDB(NetworkX):
    """
    Graph instance backed by HydraDB.
    """

    def __init__(self, config):
        """
        Creates a new HydraDB graph.

        Args:
            config: graph configuration
        """

        # Check before super() in case those required libraries are also not available
        if not HYDRADB:
            raise ImportError('HydraDB is not available - install "graph" extra to enable')

        super().__init__(config)

        # Bolt driver, opened on load or save
        self.driver = None

        # create() marks the next save as a full replace of this namespace
        self.replace = False

    def create(self):
        """
        Creates an empty in-memory graph.

        The next save replaces this namespace. A fresh index uses that to drop
        vertices left behind by a previous index.

        Returns:
            graph
        """

        self.replace = True
        return super().create()

    def load(self, path):
        """
        Loads this namespace from HydraDB into memory. The path is ignored.

        Args:
            path: path to graph
        """

        self._connect()
        self.backend = super().create()

        for node, attrs in self._nodes():
            self.backend.add_node(node, **attrs)

        for source, target, attrs in self._edges():
            self.backend.add_edge(source, target, **attrs)

        self.topics, self.categories = self._metadata()
        self.replace = False

    def save(self, path):
        """
        Reconciles this namespace with the in-memory graph. The path is ignored.

        HydraDB commits each statement on its own. A save that stops halfway is
        completed by the next save, which deletes rows no longer in memory and
        upserts the rest. When create() has run, the whole namespace is replaced.

        Args:
            path: path to save graph

        Raises:
            ValueError: raised when a vertex id is already used by a different node
        """

        self._connect()

        nodes, edges = self._rows()
        self._collisions(nodes + [self._metarow()])

        stored = self._stored()
        self._delete(stored, nodes, edges)
        self._write(NODE_UPSERT, nodes)
        self._write(EDGE_UPSERT, edges)
        self._write(META_UPSERT, [self._metarow()])
        self.replace = False

    def close(self):
        """
        Closes this graph and the Bolt driver.
        """

        super().close()

        if self.driver:
            self.driver.close()
            self.driver = None

    def filter(self, nodes, graph=None):
        """
        Creates a subgraph using nodes. The subgraph stays in memory.

        Args:
            nodes: nodes to select
            graph: optional graph used to store filtered results

        Returns:
            graph
        """

        return super().filter(nodes, graph if graph else NetworkX(self.config))

    def _connect(self):
        """
        Opens the Bolt driver if it is not already open.
        """

        if not self.driver:
            self.driver = GraphDatabase.driver(self._url(), auth=("neo4j", self._token()))
            self.driver.verify_connectivity()

    def _url(self):
        """
        Bolt URL from config, GRAPH_URL, or the local default.

        Returns:
            url
        """

        if self.config.get("url"):
            return self.config["url"]

        return os.environ.get("GRAPH_URL", "bolt://localhost:7687")

    def _token(self):
        """
        Bolt password from config or GRAPH_TOKEN. Any username is accepted.

        Returns:
            token
        """

        if "token" in self.config:
            return self.config["token"]

        return os.environ.get("GRAPH_TOKEN")

    def _graphid(self):
        """
        HydraDB graph id. This is the Bolt database name.

        Returns:
            graph id
        """

        return self.config.get("graph", "default")

    def _namespace(self):
        """
        Namespace that keeps one txtai graph distinct inside a HydraDB graph.

        Returns:
            namespace
        """

        return self.config.get("namespace", "txtai")

    def _batch(self):
        """
        Rows per write. HydraDB rejects batches larger than 1024.

        Returns:
            batch size
        """

        return min(max(int(self.config.get("batch", 1024)), 1), 1024)

    def _execute(self, query, parameters):
        """
        Runs one auto-commit statement. HydraDB rejects explicit transactions.

        Args:
            query: Cypher statement
            parameters: statement parameters

        Returns:
            list of row dicts
        """

        with self.driver.session(database=self._graphid()) as session:
            result = session.run(query, parameters)
            rows = [record.data() for record in result]
            result.consume()
            return rows

    def _write(self, query, rows):
        """
        Runs a batched write in chunks of at most 1024 rows.

        Args:
            query: Cypher statement
            rows: parameter rows
        """

        size = self._batch()
        for start in range(0, len(rows), size):
            # HydraDB rejects null parameters. None is only used locally, for the metadata collision check.
            chunk = [{key: value for key, value in row.items() if value is not None} for row in rows[start : start + size]]
            self._execute(query, {"rows": chunk})

    def _page(self, query):
        """
        Reads a statement page by page.

        Args:
            query: Cypher statement with skip and limit parameters

        Returns:
            rows
        """

        rows, skip, size = [], 0, self._batch()
        while True:
            page = self._execute(query, {"namespace": self._namespace(), "skip": skip, "limit": size})
            rows.extend(page)
            if len(page) < size:
                return rows

            skip += size

    def _vertex(self, *parts):
        """
        Non-negative vertex id for a namespace and a list of parts.

        Args:
            parts: id parts

        Returns:
            vertex id
        """

        raw = "\x1f".join([self._namespace(), *[str(part) for part in parts]])
        digest = hashlib.sha256(raw.encode()).digest()[:8]
        return int.from_bytes(digest, "big") & (2**63 - 1)

    def _rows(self):
        """
        In-memory nodes and edges as HydraDB write rows.

        Returns:
            (node rows, edge rows)
        """

        nodes = []
        for node, attrs in self.backend.nodes(data=True):
            nodes.append(
                {
                    "vertex": self._vertex("node", node),
                    "namespace": self._namespace(),
                    "node": node,
                    "attrs": json.dumps(dict(attrs)),
                }
            )

        edges = []
        for source, target, attrs in self.backend.edges(data=True):
            attrs = dict(attrs)
            weight = float(attrs.pop("weight", 0.0))
            left, right = (source, target) if source <= target else (target, source)
            edges.append(
                {
                    "source": self._vertex("node", left),
                    "target": self._vertex("node", right),
                    "edge": self._vertex("edge", left, right),
                    "weight": weight,
                    "attrs": json.dumps(attrs),
                }
            )

        return nodes, edges

    def _metarow(self):
        """
        Metadata vertex for topics and categories.

        Returns:
            row
        """

        return {
            "vertex": self._vertex("graph"),
            "namespace": self._namespace(),
            "node": None,
            "topics": json.dumps(self.topics),
            "categories": json.dumps(self.categories),
        }

    def _collisions(self, rows):
        """
        Raises when a vertex id already belongs to a different node.

        Args:
            rows: rows about to be written

        Raises:
            ValueError: raised when a stored (namespace, node) pair does not match
        """

        for row in rows:
            found = self._execute(COLLISION, {"vertex": row["vertex"]})
            for item in found:
                stored = (item.get("namespace"), item.get("node"))
                if stored != (row["namespace"], row["node"]):
                    raise ValueError(f"HydraDB id {row['vertex']} already belongs to {stored}")

    def _stored(self):
        """
        Vertex and edge ids currently stored for this namespace.

        Returns:
            (node rows, edge rows)
        """

        nodes = [{"node": node, "vertex": self._vertex("node", node)} for node, _ in self._nodes()]
        edges = []
        for source, target, _ in self._edges():
            left, right = (source, target) if source <= target else (target, source)
            edges.append({"edge": self._vertex("edge", left, right)})

        return nodes, edges

    def _delete(self, stored, nodes, edges):
        """
        Deletes vertices and edges that are not in the in-memory graph.

        A replace drops every stored row. Otherwise only stale rows are dropped.

        Args:
            stored: stored node and edge rows
            nodes: node rows to keep
            edges: edge rows to keep
        """

        storednodes, storededges = stored
        if self.replace:
            stale_nodes = [row["vertex"] for row in storednodes]
            stale_edges = [row["edge"] for row in storededges]
        else:
            live_nodes = {row["node"] for row in nodes}
            live_edges = {row["edge"] for row in edges}
            stale_nodes = [row["vertex"] for row in storednodes if row["node"] not in live_nodes]
            stale_edges = [row["edge"] for row in storededges if row["edge"] not in live_edges]

        self._write(DELETE_NODES, [{"vertex": vertex} for vertex in stale_nodes])
        self._write(DELETE_EDGES, [{"edge": edge} for edge in stale_edges])

    def _nodes(self):
        """
        Loads node ids and attributes for this namespace.

        Returns:
            list of (node, attributes)
        """

        nodes = []
        for row in self._page(NODE_READ):
            raw = row.get("attrs")
            nodes.append((row["node"], json.loads(raw) if raw else {}))

        return nodes

    def _edges(self):
        """
        Loads edges for this namespace.

        Returns:
            list of (source, target, attributes)
        """

        edges = []
        for row in self._page(EDGE_READ):
            raw = row.get("attrs")
            attrs = json.loads(raw) if raw else {}
            if row.get("weight") is not None:
                attrs["weight"] = float(row["weight"])

            edges.append((row["source"], row["target"], attrs))

        return edges

    def _metadata(self):
        """
        Loads topics and categories for this namespace.

        Returns:
            (topics, categories)
        """

        rows = self._execute(META_READ, {"namespace": self._namespace()})
        if not rows:
            return None, None

        row = rows[0]
        topics = json.loads(row["topics"]) if row.get("topics") is not None else None
        categories = json.loads(row["categories"]) if row.get("categories") is not None else None
        return topics, categories
