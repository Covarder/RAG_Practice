import logging

from app.core.config import Config


LOGGER = logging.getLogger("rag.retrieval.neo4j")


class Neo4jGraphStore:
    """可选 Neo4j 适配层：不可用时不影响主链路。"""

    def __init__(self):
        self.available = False
        self.driver = None
        self.database = Config.NEO4J_DATABASE

        if Config.GRAPH_BACKEND.lower() != "neo4j":
            LOGGER.info("Graph backend is '%s'; skip Neo4j initialization.", Config.GRAPH_BACKEND)
            return

        if not Config.NEO4J_PASSWORD:
            LOGGER.warning("NEO4J_PASSWORD is empty; Neo4j graph backend is disabled.")
            return

        try:
            from neo4j import GraphDatabase

            self.driver = GraphDatabase.driver(
                Config.NEO4J_URI,
                auth=(Config.NEO4J_USER, Config.NEO4J_PASSWORD),
            )
            # 连接性探测，便于启动时快速暴露配置问题。
            self.driver.verify_connectivity()
            self.available = True
            LOGGER.info(
                "Neo4j connected successfully (uri=%s, user=%s, database=%s).",
                Config.NEO4J_URI,
                Config.NEO4J_USER,
                self.database,
            )
        except Exception as exc:
            self.available = False
            self.driver = None
            LOGGER.warning(
                "Neo4j initialization failed; fallback to local graph retrieval. "
                "uri=%s user=%s database=%s error=%s",
                Config.NEO4J_URI,
                Config.NEO4J_USER,
                self.database,
                exc,
            )

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()

    def upsert_triplets(self, triplets: list[dict]) -> None:
        if not self.available or not triplets:
            return

        query = (
            "UNWIND $rows AS row "
            "MERGE (h:Entity {name: row.head}) "
            "MERGE (t:Entity {name: row.tail}) "
            "MERGE (h)-[r:REL {name: row.relation, source: row.source}]->(t) "
            "SET r.doc_id = row.doc_id"
        )
        with self.driver.session(database=self.database) as session:
            session.run(query, rows=triplets)

    def search_triplets(self, entities: list[str], limit: int = 5) -> list[dict]:
        if not self.available or not entities:
            return []

        query = (
            "MATCH (h:Entity)-[r:REL]->(t:Entity) "
            "WHERE h.name IN $entities OR t.name IN $entities "
            "RETURN h.name AS head, r.name AS relation, t.name AS tail, "
            "r.source AS source, r.doc_id AS doc_id "
            "LIMIT $limit"
        )

        with self.driver.session(database=self.database) as session:
            records = session.run(query, entities=entities, limit=limit)
            rows = []
            for record in records:
                rows.append(
                    {
                        "head": record.get("head"),
                        "relation": record.get("relation"),
                        "tail": record.get("tail"),
                        "source": record.get("source"),
                        "doc_id": record.get("doc_id"),
                    }
                )
            return rows

