"""Unit tests for mcp_server_milvus.server."""

from __future__ import annotations

import asyncio
import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pymilvus import DataType

from mcp_server_milvus import server


class _FakeSession:
    """Minimal weak-referenceable session sentinel for MCP Context mocks."""


def _make_ctx(connector: server.MilvusConnector, session: object) -> SimpleNamespace:
    return SimpleNamespace(
        session=session,
        request_context=SimpleNamespace(
            session=session,
            lifespan_context=server.MilvusContext(connector),
        ),
    )


def _make_connector():
    clients_by_db: dict[str, MagicMock] = {}

    def _client_factory(uri, token=None, db_name="default"):
        mock_client = MagicMock(name=f"MilvusClient({db_name})")
        mock_client.db_name = db_name
        mock_client.list_collections.return_value = [f"col_in_{db_name}"]
        mock_client.search.return_value = [[{"id": 1, "distance": 0.9}]]
        mock_client.hybrid_search.return_value = [[{"id": 1, "distance": 0.8}]]
        clients_by_db[db_name] = mock_client
        return mock_client

    return _client_factory, clients_by_db


def test_hybrid_search_uses_sparse_and_dense_params_correctly():
    factory, clients_by_db = _make_connector()
    with patch.object(server, "MilvusClient", side_effect=factory):
        connector = server.MilvusConnector(uri="http://localhost:19530")
        asyncio.run(
            connector.hybrid_search(
                collection_name="docs",
                query_text="milvus vector db",
                text_field="sparse_vec",
                vector=[0.1, 0.2, 0.3],
                vector_field="dense_vec",
                limit=5,
                sparse_radius=0.1,
                sparse_range_filter=0.9,
                dense_radius=0.3,
                dense_range_filter=0.8,
            )
        )

    client = clients_by_db["default"]
    client.hybrid_search.assert_called_once()
    reqs = client.hybrid_search.call_args.kwargs["reqs"]
    sparse_req, dense_req = reqs

    assert sparse_req.anns_field == "sparse_vec"
    assert sparse_req.param["params"]["drop_ratio_search"] == 0.2
    assert "nprobe" not in sparse_req.param["params"]
    assert sparse_req.param["params"]["radius"] == 0.1
    assert sparse_req.param["params"]["range_filter"] == 0.9

    assert dense_req.anns_field == "dense_vec"
    assert dense_req.param["params"]["nprobe"] == 10
    assert "drop_ratio_build" not in dense_req.param["params"]
    assert "drop_ratio_search" not in dense_req.param["params"]
    assert dense_req.param["params"]["radius"] == 0.3
    assert dense_req.param["params"]["range_filter"] == 0.8


def test_create_collection_accepts_type_and_name_aliases_without_mutating_input():
    factory, clients_by_db = _make_connector()
    field_schema = [
        {"name": "id", "type": "INT64", "is_primary": True},
        {"name": "embedding", "type": "FLOAT_VECTOR", "dimension": 4},
    ]
    original_snapshot = [dict(f) for f in field_schema]

    from pymilvus import MilvusClient as RealMilvusClient

    with patch.object(server, "MilvusClient", side_effect=factory) as mock_cls:
        mock_cls.create_schema.side_effect = RealMilvusClient.create_schema
        mock_cls.prepare_index_params.side_effect = (
            RealMilvusClient.prepare_index_params
        )

        connector = server.MilvusConnector(uri="http://localhost:19530")
        created = asyncio.run(
            connector.create_collection(
                collection_name="custom_docs",
                field_schema=field_schema,
            )
        )

    assert created is True
    assert field_schema == original_snapshot

    client = clients_by_db["default"]
    client.create_collection.assert_called_once()
    schema = client.create_collection.call_args.kwargs["schema"]
    fields_by_name = {f.name: f for f in schema.fields}
    assert set(fields_by_name) == {"id", "embedding"}
    assert fields_by_name["id"].dtype == DataType.INT64
    assert fields_by_name["id"].is_primary is True
    assert fields_by_name["embedding"].dtype == DataType.FLOAT_VECTOR
    assert fields_by_name["embedding"].params["dim"] == 4


def test_create_collection_accepts_canonical_datatype_and_field_name():
    factory, clients_by_db = _make_connector()
    field_schema = [
        {"field_name": "pk", "datatype": "INT64", "is_primary": True},
        {"field_name": "vec", "datatype": "FLOAT_VECTOR", "dim": 8},
    ]

    from pymilvus import MilvusClient as RealMilvusClient

    with patch.object(server, "MilvusClient", side_effect=factory) as mock_cls:
        mock_cls.create_schema.side_effect = RealMilvusClient.create_schema
        mock_cls.prepare_index_params.side_effect = (
            RealMilvusClient.prepare_index_params
        )

        connector = server.MilvusConnector(uri="http://localhost:19530")
        created = asyncio.run(
            connector.create_collection(
                collection_name="canonical_docs",
                field_schema=field_schema,
            )
        )

    assert created is True
    schema = clients_by_db["default"].create_collection.call_args.kwargs["schema"]
    fields_by_name = {f.name: f for f in schema.fields}
    assert fields_by_name["pk"].dtype == DataType.INT64
    assert fields_by_name["vec"].params["dim"] == 8


def test_create_collection_rejects_missing_or_invalid_datatype():
    factory, _ = _make_connector()
    from pymilvus import MilvusClient as RealMilvusClient

    with patch.object(server, "MilvusClient", side_effect=factory) as mock_cls:
        mock_cls.create_schema.side_effect = RealMilvusClient.create_schema
        mock_cls.prepare_index_params.side_effect = (
            RealMilvusClient.prepare_index_params
        )

        connector = server.MilvusConnector(uri="http://localhost:19530")
        with pytest.raises(ValueError, match="datatype"):
            asyncio.run(
                connector.create_collection(
                    collection_name="bad_col",
                    field_schema=[{"name": "id"}],
                )
            )
        with pytest.raises(ValueError, match="Unsupported field datatype"):
            asyncio.run(
                connector.create_collection(
                    collection_name="bad_col2",
                    field_schema=[{"name": "id", "type": "NOT_A_TYPE"}],
                )
            )


def test_text_search_supports_custom_anns_field_and_defaults_to_sparse():
    factory, clients_by_db = _make_connector()
    with patch.object(server, "MilvusClient", side_effect=factory):
        connector = server.MilvusConnector(uri="http://localhost:19530")
        ctx = _make_ctx(connector, _FakeSession())

        asyncio.run(
            server.milvus_text_search(
                collection_name="docs",
                query_text="hello",
                ctx=ctx,
            )
        )
        asyncio.run(
            server.milvus_text_search(
                collection_name="docs",
                query_text="hello",
                anns_field="bm25_sparse",
                ctx=ctx,
            )
        )

    client = clients_by_db["default"]
    assert client.search.call_count == 2
    assert client.search.call_args_list[0].kwargs["anns_field"] == "sparse"
    assert client.search.call_args_list[1].kwargs["anns_field"] == "bm25_sparse"


def test_use_database_isolates_concurrent_sessions():
    factory, clients_by_db = _make_connector()
    with patch.object(server, "MilvusClient", side_effect=factory) as mock_cls:
        connector = server.MilvusConnector(uri="http://localhost:19530")
        session_a = _FakeSession()
        session_b = _FakeSession()
        ctx_a = _make_ctx(connector, session_a)
        ctx_b = _make_ctx(connector, session_b)

        # Session A switches to 'analytics'; Session B must remain on 'default'.
        msg = asyncio.run(server.milvus_use_database("analytics", ctx=ctx_a))
        assert "analytics" in msg

        res_a = asyncio.run(server.milvus_list_collections(ctx=ctx_a))
        res_b = asyncio.run(server.milvus_list_collections(ctx=ctx_b))

        assert "col_in_analytics" in res_a
        assert "col_in_default" in res_b
        assert set(clients_by_db) == {"default", "analytics"}

        # Switching Session A back to 'default' reuses cached client (no extra instantiation).
        asyncio.run(server.milvus_use_database("default", ctx=ctx_a))
        assert mock_cls.call_count == 2
        res_a_back = asyncio.run(server.milvus_list_collections(ctx=ctx_a))
        assert "col_in_default" in res_a_back

        connector.close()
        clients_by_db["default"].close.assert_called_once()
        clients_by_db["analytics"].close.assert_called_once()


def test_parse_arguments_and_main_configurable_host(monkeypatch):
    monkeypatch.delenv("MCP_HOST", raising=False)
    args_default = server.parse_arguments(["--sse"])
    assert args_default.host == "localhost"

    args_cli = server.parse_arguments(["--sse", "--host", "0.0.0.0", "--port", "9000"])
    assert args_cli.host == "0.0.0.0"
    assert args_cli.port == 9000

    monkeypatch.setenv("MCP_HOST", "0.0.0.0")
    args_env = server.parse_arguments(["--streamable-http"])
    assert args_env.host == "0.0.0.0"

    with (
        patch.object(server, "load_dotenv"),
        patch.object(server, "parse_arguments", return_value=args_cli),
        patch.object(server.mcp, "run") as mock_run,
    ):
        server.main()
        assert server.mcp.settings.host == "0.0.0.0"
        assert server.mcp.settings.port == 9000
        mock_run.assert_called_once_with(transport="sse")


def test_dockerfile_binds_all_interfaces():
    dockerfile = pathlib.Path(__file__).resolve().parents[1] / "Dockerfile"
    content = dockerfile.read_text(encoding="utf-8")
    assert '"--host", "0.0.0.0"' in content
