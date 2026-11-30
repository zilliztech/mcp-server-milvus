import argparse
import os
import weakref
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any, AsyncIterator, Iterator, Optional
from dotenv import load_dotenv
import json
from mcp.server.fastmcp.server import FastMCP, Context
from pymilvus import (
    MilvusClient,
    DataType,
    AnnSearchRequest,
    RRFRanker,
)

_ACTIVE_SESSION: ContextVar[Optional[Any]] = ContextVar("active_mcp_session", default=None)


def _extract_session(ctx: Optional[Context]) -> Optional[Any]:
    """Extract the MCP session object from a FastMCP Context if available."""
    if ctx is None:
        return None
    session = getattr(ctx, "session", None)
    if session is not None:
        return session
    request_ctx = getattr(ctx, "request_context", None)
    return getattr(request_ctx, "session", None) if request_ctx is not None else None


class MilvusConnector:
    def __init__(
        self, uri: str, token: Optional[str] = None, db_name: Optional[str] = "default"
    ):
        self.uri = uri
        self.token = token
        self.default_db_name = db_name or "default"
        self._active_default_db = self.default_db_name
        self._clients: dict[str, MilvusClient] = {
            self.default_db_name: MilvusClient(
                uri=uri, token=token, db_name=self.default_db_name
            )
        }
        self._session_dbs: weakref.WeakKeyDictionary[Any, str] = (
            weakref.WeakKeyDictionary()
        )
        self._fallback_session_dbs: dict[int, str] = {}

    def _get_session_db(self, session: Optional[Any]) -> str:
        if session is None:
            return self._active_default_db
        try:
            return self._session_dbs.get(session, self.default_db_name)
        except TypeError:
            return self._fallback_session_dbs.get(id(session), self.default_db_name)

    def _set_session_db(self, session: Optional[Any], db_name: str) -> None:
        if session is None:
            self._active_default_db = db_name
            return
        try:
            self._session_dbs[session] = db_name
        except TypeError:
            self._fallback_session_dbs[id(session)] = db_name

    def _get_or_create_client(self, db_name: str) -> MilvusClient:
        if db_name not in self._clients:
            self._clients[db_name] = MilvusClient(
                uri=self.uri, token=self.token, db_name=db_name
            )
        return self._clients[db_name]

    @property
    def client(self) -> MilvusClient:
        """Return the MilvusClient bound to the current session's active database."""
        db_name = self._get_session_db(_ACTIVE_SESSION.get())
        return self._get_or_create_client(db_name)

    @client.setter
    def client(self, value: MilvusClient) -> None:
        db_name = self._get_session_db(_ACTIVE_SESSION.get())
        self._clients[db_name] = value

    @contextmanager
    def session_context(self, ctx: Optional[Context]) -> Iterator[None]:
        """Bind the calling MCP request's session for task-local database routing."""
        token = _ACTIVE_SESSION.set(_extract_session(ctx))
        try:
            yield
        finally:
            _ACTIVE_SESSION.reset(token)

    def close(self) -> None:
        """Close all cached MilvusClient connections."""
        for client in self._clients.values():
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                close_fn()
        self._clients.clear()

    async def list_collections(self) -> list[str]:
        """List all collections in the database."""
        try:
            return self.client.list_collections()
        except Exception as e:
            raise ValueError(f"Failed to list collections: {str(e)}")

    async def get_collection_info(self, collection_name: str) -> dict:
        """Get detailed information about a collection."""
        try:
            return self.client.describe_collection(collection_name)
        except Exception as e:
            raise ValueError(f"Failed to get collection info: {str(e)}")

    async def search_collection(
        self,
        collection_name: str,
        query_text: str,
        limit: int = 5,
        output_fields: Optional[list[str]] = None,
        drop_ratio: float = 0.2,
        anns_field: str = "sparse",
    ) -> list[dict]:
        """
        Perform full text search on a collection.

        Args:
            collection_name: Name of collection to search
            query_text: Text to search for
            limit: Maximum number of results
            output_fields: Fields to return in results
            drop_ratio: Proportion of low-frequency terms to ignore (0.0-1.0)
            anns_field: Name of the sparse/BM25 vector field to search (default: "sparse")
        """
        try:
            search_params = {"params": {"drop_ratio_search": drop_ratio}}

            results = self.client.search(
                collection_name=collection_name,
                data=[query_text],
                anns_field=anns_field,
                limit=limit,
                output_fields=output_fields,
                search_params=search_params,
            )
            return results
        except Exception as e:
            raise ValueError(f"Search failed: {str(e)}")

    async def query_collection(
        self,
        collection_name: str,
        filter_expr: str,
        output_fields: Optional[list[str]] = None,
        limit: int = 10,
    ) -> list[dict]:
        """Query collection using filter expressions."""
        try:
            return self.client.query(
                collection_name=collection_name,
                filter=filter_expr,
                output_fields=output_fields,
                limit=limit,
            )
        except Exception as e:
            raise ValueError(f"Query failed: {str(e)}")

    async def vector_search(
        self,
        collection_name: str,
        vector: list[float],
        vector_field: str,
        limit: int = 5,
        output_fields: Optional[list[str]] = None,
        metric_type: str = "COSINE",
        filter_expr: Optional[str] = None,
        radius: Optional[float] = None,
        range_filter: Optional[float] = None,
    ) -> list[dict]:
        """
        Perform vector similarity search on a collection.

        Args:
            collection_name: Name of collection to search
            vector: Query vector
            vector_field: Field containing vectors to search
            limit: Maximum number of results
            output_fields: Fields to return in results
            metric_type: Distance metric (COSINE, L2, IP)
            filter_expr: Optional filter expression
            radius: Optional lower bound for range search
            range_filter: Optional upper bound for range search
        """
        try:
            search_params = {"metric_type": metric_type, "params": {"nprobe": 10}}
            if radius is not None:
                search_params["params"]["radius"] = radius
            if range_filter is not None:
                search_params["params"]["range_filter"] = range_filter

            results = self.client.search(
                collection_name=collection_name,
                data=[vector],
                anns_field=vector_field,
                search_params=search_params,
                limit=limit,
                output_fields=output_fields,
                filter=filter_expr,
            )
            return results
        except Exception as e:
            raise ValueError(f"Vector search failed: {str(e)}")

    async def text_similarity_search(
        self,
        collection_name: str,
        query_text: str,
        anns_field: str,
        limit: int = 5,
        output_fields: Optional[list[str]] = None,
        metric_type: str = "COSINE",
        filter_expr: Optional[str] = None,
        radius: Optional[float] = None,
        range_filter: Optional[float] = None,
    ) -> list[dict]:
        """
        Perform text similarity search on a collection.

        Args:
            collection_name: Name of collection to search
            query_text: Text query for similarity search
            anns_field: Field name for text search
            limit: Maximum number of results
            output_fields: Fields to return in results
            metric_type: Distance metric (COSINE, L2, IP)
            filter_expr: Optional filter expression
            radius: Optional lower bound for range search
            range_filter: Optional upper bound for range search
        """
        try:
            search_params = {"metric_type": metric_type, "params": {"nprobe": 10}}
            if radius is not None:
                search_params["params"]["radius"] = radius
            if range_filter is not None:
                search_params["params"]["range_filter"] = range_filter

            results = self.client.search(
                collection_name=collection_name,
                data=[query_text],
                anns_field=anns_field,
                search_params=search_params,
                limit=limit,
                output_fields=output_fields,
                filter=filter_expr,
            )
            return results
        except Exception as e:
            raise ValueError(f"Text similarity search failed: {str(e)}")

    async def hybrid_search(
        self,
        collection_name: str,
        query_text: str,
        text_field: str,
        vector: list[float],
        vector_field: str,
        limit: int,
        output_fields: Optional[list[str]] = None,
        filter_expr: Optional[str] = None,
        sparse_radius: Optional[float] = None,
        sparse_range_filter: Optional[float] = None,
        dense_radius: Optional[float] = None,
        dense_range_filter: Optional[float] = None,
    ) -> list[dict]:
        """
        Perform hybrid search combining BM25 text search and vector search with RRF ranking.

        Args:
            collection_name: Name of collection to search
            query_text: Text query for BM25 search
            text_field: Field name for text search
            vector: Query vector for dense vector search
            vector_field: Field name for vector search
            limit: Maximum number of results
            output_fields: Fields to return in results
            filter_expr: Optional filter expression
            sparse_radius: Optional lower bound for sparse range search
            sparse_range_filter: Optional upper bound for sparse range search
            dense_radius: Optional lower bound for dense range search
            dense_range_filter: Optional upper bound for dense range search
        """
        try:
            sparse_params = {"params": {"drop_ratio_search": 0.2}}
            dense_params = {"params": {"nprobe": 10}}
            if sparse_radius is not None:
                sparse_params["params"]["radius"] = sparse_radius
            if sparse_range_filter is not None:
                sparse_params["params"]["range_filter"] = sparse_range_filter
            if dense_radius is not None:
                dense_params["params"]["radius"] = dense_radius
            if dense_range_filter is not None:
                dense_params["params"]["range_filter"] = dense_range_filter
            # BM25 search request
            sparse_request = AnnSearchRequest(
                data=[query_text],
                anns_field=text_field,
                param=sparse_params,
                limit=limit,
            )
            # dense vector search request
            dense_request = AnnSearchRequest(
                data=[vector],
                anns_field=vector_field,
                param=dense_params,
                limit=limit,
            )
            # hybrid search
            results = self.client.hybrid_search(
                collection_name=collection_name,
                reqs=[sparse_request, dense_request],
                ranker=RRFRanker(60),
                limit=limit,
                output_fields=output_fields,
                filter=filter_expr,
            )

            return results

        except Exception as e:
            raise ValueError(f"Hybrid search failed: {str(e)}")

    async def create_collection(
        self,
        collection_name: str,
        auto_id: bool = True,
        dimension: int = 768,
        primary_field_name: str = "id",
        vector_field_name: str = "vector",
        metric_type: str = "COSINE",
        field_schema: list[dict[str, Any]] = None,
        index_params: list[dict[str, Any]] = None,
        **kwargs: Any
    ) -> bool:
        """
        Create a new collection with quick setup or customized schema.

        Args:
            collection_name: Name for the new collection
            auto_id: whether to auto generate id, default to True
            dimension: vector dimension, default to 768; for quick setup and will be ignored if field_schema is provided
            primary_field_name: name of the primary field, default to "id"; for quick setup and will be ignored if field_schema is provided
            vector_field_name: name of the vector field, default to "vector"; for quick setup and will be ignored if field_schema is provided
            metric_type: metric type, default to "COSINE"; for quick setup and will be ignored if field_schema is provided
            field_schema: List of field schema, each element is a dictionary with keys such as:
                - field_name (or name): name of the field
                - datatype (or type): DataType name (e.g. "INT64", "VARCHAR", "FLOAT_VECTOR")
                - dim (or dimension): vector dimension for vector fields
            index_params: List of indexes with parameters, each element is a dictionary with the following keys:
                - field_name: name of the field to index
                - index_type: index type
                - **kwargs: other optional index parameters
                Default to None, which means no index will be created. If field_schema is not None, you will need to create index and then load collection manually after collection creation.
            **kwargs: Additional parameters for the collection creation
        """
        try:
            # Check if collection already exists
            if collection_name in self.client.list_collections():
                raise ValueError(f"Collection '{collection_name}' already exists")

            schema_kwargs = {
                "auto_id": auto_id,
                "enable_dynamic_field": kwargs.get("enable_dynamic_field", True),
            }
            if "partition_key_isolation" in kwargs:
                schema_kwargs["partition_key_isolation"] = kwargs["partition_key_isolation"]

            if field_schema is not None:
                schema = MilvusClient.create_schema(**schema_kwargs)
                for raw_field in field_schema:
                    field_kwargs = dict(raw_field)
                    if "field_name" not in field_kwargs and "name" in field_kwargs:
                        field_kwargs["field_name"] = field_kwargs.pop("name")
                    if "datatype" not in field_kwargs and "type" in field_kwargs:
                        field_kwargs["datatype"] = field_kwargs.pop("type")
                    if "dim" not in field_kwargs and "dimension" in field_kwargs:
                        field_kwargs["dim"] = field_kwargs.pop("dimension")

                    if "datatype" not in field_kwargs:
                        raise ValueError(
                            "Each field in field_schema must specify 'datatype' or 'type'"
                        )
                    raw_dtype = field_kwargs["datatype"]
                    if isinstance(raw_dtype, str):
                        dtype = getattr(DataType, raw_dtype.upper(), None)
                        if dtype is None:
                            raise ValueError(f"Unsupported field datatype: '{raw_dtype}'")
                        field_kwargs["datatype"] = dtype
                    schema.add_field(**field_kwargs)
            else:
                schema = None

            built_index_params = MilvusClient.prepare_index_params()
            if index_params is not None and len(index_params) > 0:
                for index_kwargs in index_params:
                    built_index_params.add_index(**index_kwargs)

            # Create collection
            self.client.create_collection(
                collection_name=collection_name,
                auto_id=auto_id,
                dimension=dimension,
                primary_field_name=primary_field_name,
                vector_field_name=vector_field_name,
                metric_type=metric_type,
                schema=schema,
                index_params=built_index_params if index_params is not None else None,
                **kwargs
            )

            return True
        except Exception as e:
            raise ValueError(f"Failed to create collection: {str(e)}")

    async def insert_data(
        self, collection_name: str, data: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """
        Insert data into a collection.

        Args:
            collection_name: Name of collection
            data: List of dictionaries, each representing a record
        """
        try:
            result = self.client.insert(collection_name=collection_name, data=data)
            return result
        except Exception as e:
            raise ValueError(f"Insert failed: {str(e)}")

    async def delete_entities(
        self, collection_name: str, filter_expr: str
    ) -> dict[str, Any]:
        """
        Delete entities from a collection based on filter expression.

        Args:
            collection_name: Name of collection
            filter_expr: Filter expression to select entities to delete
        """
        try:
            result = self.client.delete(
                collection_name=collection_name, filter=filter_expr
            )
            return result
        except Exception as e:
            raise ValueError(f"Delete failed: {str(e)}")

    async def get_collection_stats(self, collection_name: str) -> dict[str, Any]:
        """
        Get statistics about a collection.

        Args:
            collection_name: Name of collection
        """
        try:
            return self.client.get_collection_stats(collection_name)
        except Exception as e:
            raise ValueError(f"Failed to get collection stats: {str(e)}")

    async def multi_vector_search(
        self,
        collection_name: str,
        vectors: list[list[float]],
        vector_field: str,
        limit: int = 5,
        output_fields: Optional[list[str]] = None,
        metric_type: str = "COSINE",
        filter_expr: Optional[str] = None,
        search_params: Optional[dict[str, Any]] = None,
    ) -> list[list[dict]]:
        """
        Perform vector similarity search with multiple query vectors.

        Args:
            collection_name: Name of collection to search
            vectors: List of query vectors
            vector_field: Field containing vectors to search
            limit: Maximum number of results per query
            output_fields: Fields to return in results
            metric_type: Distance metric (COSINE, L2, IP)
            filter_expr: Optional filter expression
            search_params: Additional search parameters
        """
        try:
            if search_params is None:
                search_params = {"metric_type": metric_type, "params": {"nprobe": 10}}

            results = self.client.search(
                collection_name=collection_name,
                data=vectors,
                anns_field=vector_field,
                search_params=search_params,
                limit=limit,
                output_fields=output_fields,
                filter=filter_expr,
            )
            return results
        except Exception as e:
            raise ValueError(f"Multi-vector search failed: {str(e)}")

    async def create_index(
        self,
        collection_name: str,
        field_name: str,
        index_type: str = "IVF_FLAT",
        metric_type: str = "COSINE",
        params: Optional[dict[str, Any]] = None,
    ) -> bool:
        """
        Create an index on a vector field.

        Args:
            collection_name: Name of collection
            field_name: Field to index
            index_type: Type of index (IVF_FLAT, HNSW, etc.)
            metric_type: Distance metric (COSINE, L2, IP)
            params: Additional index parameters
        """
        try:
            if params is None:
                params = {"nlist": 1024}

            index_params = {
                "index_type": index_type,
                "metric_type": metric_type,
                "params": params,
            }

            self.client.create_index(
                collection_name=collection_name,
                field_name=field_name,
                index_params=index_params,
            )
            return True
        except Exception as e:
            raise ValueError(f"Failed to create index: {str(e)}")

    async def bulk_insert(
        self, collection_name: str, data: dict[str, list[Any]], batch_size: int = 1000
    ) -> list[dict[str, Any]]:
        """
        Insert data in batches for better performance.

        Args:
            collection_name: Name of collection
            data: Dictionary mapping field names to lists of values
            batch_size: Number of records per batch
        """
        try:
            results = []
            field_names = list(data.keys())
            total_records = len(data[field_names[0]])

            for i in range(0, total_records, batch_size):
                batch_data = {
                    field: data[field][i : i + batch_size] for field in field_names
                }

                result = self.client.insert(
                    collection_name=collection_name, data=batch_data
                )
                results.append(result)

            return results
        except Exception as e:
            raise ValueError(f"Bulk insert failed: {str(e)}")

    async def load_collection(
        self, collection_name: str, replica_number: int = 1
    ) -> bool:
        """
        Load a collection into memory for search and query.

        Args:
            collection_name: Name of collection to load
            replica_number: Number of replicas
        """
        try:
            self.client.load_collection(
                collection_name=collection_name, replica_number=replica_number
            )
            return True
        except Exception as e:
            raise ValueError(f"Failed to load collection: {str(e)}")

    async def release_collection(self, collection_name: str) -> bool:
        """
        Release a collection from memory.

        Args:
            collection_name: Name of collection to release
        """
        try:
            self.client.release_collection(collection_name=collection_name)
            return True
        except Exception as e:
            raise ValueError(f"Failed to release collection: {str(e)}")

    async def get_query_segment_info(self, collection_name: str) -> dict[str, Any]:
        """
        Get information about query segments.

        Args:
            collection_name: Name of collection
        """
        try:
            return self.client.get_query_segment_info(collection_name)
        except Exception as e:
            raise ValueError(f"Failed to get query segment info: {str(e)}")

    async def upsert_data(
        self, collection_name: str, data: dict[str, list[Any]]
    ) -> dict[str, Any]:
        """
        Upsert data into a collection (insert or update if exists).

        Args:
            collection_name: Name of collection
            data: Dictionary mapping field names to lists of values
        """
        try:
            result = self.client.upsert(collection_name=collection_name, data=data)
            return result
        except Exception as e:
            raise ValueError(f"Upsert failed: {str(e)}")

    async def get_index_info(
        self, collection_name: str, field_name: Optional[str] = None
    ) -> dict[str, Any]:
        """
        Get information about indexes in a collection.

        Args:
            collection_name: Name of collection
            field_name: Optional specific field to get index info for
        """
        try:
            return self.client.describe_index(
                collection_name=collection_name, index_name=field_name
            )
        except Exception as e:
            raise ValueError(f"Failed to get index info: {str(e)}")

    async def get_collection_loading_progress(
        self, collection_name: str
    ) -> dict[str, Any]:
        """
        Get the loading progress of a collection.

        Args:
            collection_name: Name of collection
        """
        try:
            return self.client.get_load_state(collection_name)
        except Exception as e:
            raise ValueError(f"Failed to get loading progress: {str(e)}")

    async def list_databases(self) -> list[str]:
        """List all databases in the Milvus instance."""
        try:
            return self.client.list_databases()
        except Exception as e:
            raise ValueError(f"Failed to list databases: {str(e)}")

    async def use_database(self, db_name: str, session: Optional[Any] = None) -> bool:
        """Switch to a different database for the active session without mutating other sessions.

        Args:
            db_name: Name of the database to use
            session: Optional MCP session; defaults to the active ContextVar session
        """
        try:
            self._get_or_create_client(db_name)
            target_session = session if session is not None else _ACTIVE_SESSION.get()
            self._set_session_db(target_session, db_name)
            return True
        except Exception as e:
            raise ValueError(f"Failed to switch database: {str(e)}")


class MilvusContext:
    def __init__(self, connector: MilvusConnector):
        self.connector = connector


@asynccontextmanager
async def server_lifespan(server: FastMCP) -> AsyncIterator[MilvusContext]:
    """Manage application lifecycle for Milvus connector."""
    config = server.config

    connector = MilvusConnector(
        uri=config.get("milvus_uri", "http://localhost:19530"),
        token=config.get("milvus_token"),
        db_name=config.get("db_name", "default"),
    )

    try:
        yield MilvusContext(connector)
    finally:
        connector.close()


mcp = FastMCP(name="Milvus", lifespan=server_lifespan)


@mcp.tool()
async def milvus_text_search(
    collection_name: str,
    query_text: str,
    limit: int = 5,
    output_fields: Optional[list[str]] = None,
    drop_ratio: float = 0.2,
    anns_field: str = "sparse",
    ctx: Context = None,
) -> str:
    """
    Search for documents using full text search in a Milvus collection.

    Args:
        collection_name: Name of the collection to search
        query_text: Text to search for
        limit: Maximum number of results to return
        output_fields: Fields to include in results
        drop_ratio: Proportion of low-frequency terms to ignore (0.0-1.0)
        anns_field: Name of the sparse/BM25 vector field to search (default: "sparse")
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            results = await connector.search_collection(
                collection_name=collection_name,
                query_text=query_text,
                limit=limit,
                output_fields=output_fields,
                drop_ratio=drop_ratio,
                anns_field=anns_field,
            )

        output = (
            f"Search results for '{query_text}' in collection '{collection_name}':\n\n"
        )
        for result in results:
            output += f"{result}\n\n"

        return output
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_list_collections(ctx: Context) -> str:
    """List all collections in the database."""
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            collections = await connector.list_collections()
        return f"Collections in database:\n{', '.join(collections)}"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_query(
    collection_name: str,
    filter_expr: str,
    output_fields: Optional[list[str]] = None,
    limit: int = 10,
    ctx: Context = None,
) -> str:
    """
    Query collection using filter expressions.

    Args:
        collection_name: Name of the collection to query
        filter_expr: Filter expression (e.g. 'age > 20')
        output_fields: Fields to include in results
        limit: Maximum number of results
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            results = await connector.query_collection(
                collection_name=collection_name,
                filter_expr=filter_expr,
                output_fields=output_fields,
                limit=limit,
            )

        output = (
            f"Query results for '{filter_expr}' in collection '{collection_name}':\n\n"
        )
        for result in results:
            output += f"{result}\n\n"

        return output
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_vector_search(
    collection_name: str,
    vector: list[float],
    vector_field: str = "vector",
    limit: int = 5,
    output_fields: Optional[list[str]] = None,
    metric_type: str = "COSINE",
    filter_expr: Optional[str] = None,
    radius: Optional[float] = None,
    range_filter: Optional[float] = None,
    ctx: Context = None,
) -> str:
    """
    Perform vector similarity search on a collection.

    Args:
        collection_name: Name of the collection to search
        vector: Query vector
        vector_field: Field containing vectors to search
        limit: Maximum number of results
        output_fields: Fields to include in results
        metric_type: Distance metric (COSINE, L2, IP)
        filter_expr: Optional filter expression
        radius: Optional lower bound for range search
        range_filter: Optional upper bound for range search
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            results = await connector.vector_search(
                collection_name=collection_name,
                vector=vector,
                vector_field=vector_field,
                limit=limit,
                output_fields=output_fields,
                metric_type=metric_type,
                filter_expr=filter_expr,
                radius=radius,
                range_filter=range_filter,
            )

        output = f"Vector search results for '{collection_name}':\n\n"
        for result in results:
            output += f"{result}\n\n"

        return output
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_hybrid_search(
    collection_name: str,
    query_text: str,
    text_field: str,
    vector: list[float],
    vector_field: str,
    limit: int = 5,
    output_fields: Optional[list[str]] = None,
    filter_expr: Optional[str] = None,
    sparse_radius: Optional[float] = None,
    sparse_range_filter: Optional[float] = None,
    dense_radius: Optional[float] = None,
    dense_range_filter: Optional[float] = None,
    ctx: Context = None,
) -> str:
    """
    Perform hybrid search combining text and vector search.

    Args:
        collection_name: Name of collection to search
        query_text: Text query for BM25 search
        text_field: Field name for text search
        vector: Query vector for dense vector search
        vector_field: Field name for vector search
        limit: Maximum number of results
        output_fields: Fields to return in results
        filter_expr: Optional filter expression
        sparse_radius: Optional lower bound for sparse range search
        sparse_range_filter: Optional upper bound for sparse range search
        dense_radius: Optional lower bound for dense range search
        dense_range_filter: Optional upper bound for dense range search
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            results = await connector.hybrid_search(
                collection_name=collection_name,
                query_text=query_text,
                text_field=text_field,
                vector=vector,
                vector_field=vector_field,
                limit=limit,
                output_fields=output_fields,
                filter_expr=filter_expr,
                sparse_radius=sparse_radius,
                sparse_range_filter=sparse_range_filter,
                dense_radius=dense_radius,
                dense_range_filter=dense_range_filter,
            )

        output = (
            f"Hybrid search results for text '{query_text}' in '{collection_name}':\n\n"
        )
        for result in results:
            output += f"{result}\n\n"

        return output
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_text_similarity_search(
    collection_name: str,
    query_text: str,
    anns_field: str,
    limit: int = 5,
    output_fields: Optional[list[str]] = None,
    metric_type: str = "COSINE",
    filter_expr: Optional[str] = None,
    radius: Optional[float] = None,
    range_filter: Optional[float] = None,
    ctx: Context = None,
) -> str:
    """
    Perform text similarity search on a collection.

    Args:
        collection_name: Name of collection to search
        query_text: Text query for similarity search
        anns_field: Field name for text search
        limit: Maximum number of results
        output_fields: Fields to include in results
        metric_type: Distance metric (COSINE, L2, IP)
        filter_expr: Optional filter expression
        radius: Optional lower bound for range search
        range_filter: Optional upper bound for range search
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            results = await connector.text_similarity_search(
                collection_name=collection_name,
                query_text=query_text,
                anns_field=anns_field,
                limit=limit,
                output_fields=output_fields,
                metric_type=metric_type,
                filter_expr=filter_expr,
                radius=radius,
                range_filter=range_filter,
            )

        output = f"Text similarity search results for '{query_text}' in '{collection_name}':\n\n"
        for result in results:
            output += f"{result}\n\n"

        return output
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_create_collection(
    collection_name: str,
    auto_id: bool = True,
    dimension: Optional[int] = 768,
    primary_field_name: Optional[str] = "id",
    vector_field_name: Optional[str] = "vector",
    metric_type: Optional[str] = "COSINE",
    field_schema: Optional[list[dict[str, Any]]] = None,
    index_params: Optional[list[dict[str, Any]]] = None,
    other_kwargs: Optional[dict[str, Any]] = None,
    ctx: Context = None,
) -> str:
    """
    Create a new collection with specified schema.

    Args:
        collection_name: Name for the new collection
        auto_id: whether to auto generate id, default to True
        dimension: vector dimension, default to 768; for quick setup and will be ignored if field_schema is provided
        primary_field_name: name of the primary field, default to "id"; for quick setup and will be ignored if field_schema is provided
        vector_field_name: name of the vector field, default to "vector"; for quick setup and will be ignored if field_schema is provided
        metric_type: metric type, default to "COSINE"; for quick setup and will be ignored if field_schema is provided
        field_schema: List of field schema, each element is a dictionary with keys such as:
            - field_name (or name): name of the field
            - datatype (or type): DataType name (e.g. "INT64", "VARCHAR", "FLOAT_VECTOR")
            - dim (or dimension): vector dimension for vector fields
        index_params: Optional list of index parameters, each element is a dictionary with the following keys:
            - field_name: name of the field to index
            - index_type: index type
            - **kwargs: other optional index parameters
        other_kwargs: Additional keyword arguments for the collection creation
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            await connector.create_collection(
                collection_name=collection_name,
                auto_id=auto_id,
                dimension=dimension,
                primary_field_name=primary_field_name,
                vector_field_name=vector_field_name,
                metric_type=metric_type,
                field_schema=field_schema,
                index_params=index_params,
                **(other_kwargs if other_kwargs is not None else {})
            )

        return f"Collection '{collection_name}' created successfully"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_insert_data(
    collection_name: str, data: list[dict[str, Any]], ctx: Context = None
) -> str:
    """
    Insert data into a collection.

    Args:
        collection_name: Name of collection
        data: List of dictionaries, each representing a record
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            result = await connector.insert_data(collection_name=collection_name, data=data)

        return f"Data inserted into collection '{collection_name}' with result: {str(result)}"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_delete_entities(
    collection_name: str, filter_expr: str, ctx: Context = None
) -> str:
    """
    Delete entities from a collection based on filter expression.

    Args:
        collection_name: Name of collection
        filter_expr: Filter expression to select entities to delete
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            result = await connector.delete_entities(
                collection_name=collection_name, filter_expr=filter_expr
            )

        return f"Entities deleted from collection '{collection_name}' with result: {str(result)}"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_load_collection(
    collection_name: str, replica_number: int = 1, ctx: Context = None
) -> str:
    """
    Load a collection into memory for search and query.

    Args:
        collection_name: Name of collection to load
        replica_number: Number of replicas
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            await connector.load_collection(
                collection_name=collection_name, replica_number=replica_number
            )

        return f"Collection '{collection_name}' loaded successfully with {replica_number} replica(s)"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_release_collection(collection_name: str, ctx: Context = None) -> str:
    """
    Release a collection from memory.

    Args:
        collection_name: Name of collection to release
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            await connector.release_collection(collection_name=collection_name)

        return f"Collection '{collection_name}' released successfully"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_list_databases(ctx: Context = None) -> str:
    """List all databases in the Milvus instance."""
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            databases = await connector.list_databases()
        return f"Databases in Milvus instance:\n{', '.join(databases)}"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_use_database(db_name: str, ctx: Context = None) -> str:
    """
    Switch to a different database.

    Args:
        db_name: Name of the database to use
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            await connector.use_database(db_name)

        return f"Switched to database '{db_name}' successfully"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
async def milvus_get_collection_info(collection_name: str, ctx: Context = None) -> str:
    """
    Lists detailed information about a specific collection

    Args:
        collection_name: Name of collection to load
    """
    try:
        connector = ctx.request_context.lifespan_context.connector
        with connector.session_context(ctx):
            collection_info = await connector.get_collection_info(collection_name)
        info_str = json.dumps(collection_info, indent=2, default=list)
        return f"Collection information:\n{info_str}"
    except Exception as e:
        return f"Error: {str(e)}"


def parse_arguments(argv: Optional[list[str]] = None):
    parser = argparse.ArgumentParser(description="Milvus MCP Server")
    parser.add_argument(
        "--milvus-uri",
        type=str,
        default="http://localhost:19530",
        help="Milvus server URI",
    )
    parser.add_argument(
        "--milvus-token", type=str, default=None, help="Milvus authentication token"
    )
    parser.add_argument(
        "--milvus-db", type=str, default="default", help="Milvus database name"
    )
    parser.add_argument("--sse", action="store_true", help="Enable SSE mode")
    parser.add_argument(
        "--streamable-http",
        dest="streamable_http",
        action="store_true",
        help="Enable Streamable HTTP transport (recommended for production)"
    )
    parser.add_argument(
        "--stateless",
        action="store_true",
        help="Run in stateless mode (no session persistence, for Streamable HTTP only)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("MCP_HOST", "localhost"),
        help="Host address for SSE/Streamable HTTP server (default: MCP_HOST or localhost)",
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Port number for SSE/Streamable HTTP server"
    )
    return parser.parse_args(argv)


def main():
    load_dotenv()
    args = parse_arguments()

    mcp.config = {
        "milvus_uri": os.environ.get("MILVUS_URI", args.milvus_uri),
        "milvus_token": os.environ.get("MILVUS_TOKEN", args.milvus_token),
        "db_name": os.environ.get("MILVUS_DB", args.milvus_db),
    }
    if args.sse:
        mcp.settings.port = args.port
        mcp.settings.host = args.host
        mcp.run(transport="sse")
    elif args.streamable_http:
        mcp.settings.port = args.port
        mcp.settings.host = args.host
        if args.stateless:
            mcp.settings.stateless_http = True
            mcp.settings.json_response = True
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
