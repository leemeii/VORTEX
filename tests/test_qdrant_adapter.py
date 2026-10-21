from vortex.materialize import MaterializedSeed
from vortex.qdrant_adapter import QdrantAdapter, QdrantConnectionConfig, _collection_name, _qdrant_quantization


def test_qdrant_metric_mapping_for_dense_metrics():
    adapter = QdrantAdapter(QdrantConnectionConfig(url="http://localhost:6333"))

    assert adapter.validate_metric("l1") == "Manhattan"
    assert adapter.validate_metric("l2") == "Euclid"
    assert adapter.validate_metric("cosine") == "Cosine"
    assert adapter.validate_metric("ip") == "Dot"


def test_qdrant_quantization_maps_seed_config_to_model_objects():
    scalar = _qdrant_quantization(_FakeQdrant, _seed({"kind": "scalar", "params": {"always_ram": True}}))
    product = _qdrant_quantization(_FakeQdrant, _seed({"kind": "product", "params": {"nbits": 4}}))
    binary = _qdrant_quantization(_FakeQdrant, _seed({"kind": "binary", "params": {"always_ram": False}}))

    assert scalar.kind == "scalar"
    assert scalar.value.always_ram is True
    assert product.kind == "product"
    assert product.value.compression == "X16"
    assert binary.kind == "binary"
    assert binary.value.always_ram is False


def test_qdrant_collection_name_uses_execution_token_to_avoid_parallel_collisions():
    first = _collection_name("qdrant/l2/tiny/q000000/cfg000", "run-a")
    second = _collection_name("qdrant/l2/tiny/q000000/cfg000", "run-b")

    assert first != second
    assert first.startswith("vortex_")
    assert second.startswith("vortex_")


class _Box:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _Quantization:
    def __init__(self, **kwargs):
        self.kind, self.value = next(iter(kwargs.items()))


class _Models:
    ScalarType = _Box(INT8="INT8")
    CompressionRatio = _Box(X8="X8", X16="X16")
    ScalarQuantization = _Quantization
    ProductQuantization = _Quantization
    BinaryQuantization = _Quantization
    ScalarQuantizationConfig = _Box
    ProductQuantizationConfig = _Box
    BinaryQuantizationConfig = _Box


class _FakeQdrant:
    models = _Models


def _seed(quantization_config):
    return MaterializedSeed(
        seed_id="qdrant/l2/tiny/q000000/cfg000",
        target="qdrant",
        metric="l2",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=4,
        query_vector=[0.0, 0.0, 0.0, 0.0],
        candidate_ids=[1, 2, 3],
        candidate_vectors=[[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]],
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config=quantization_config,
    )
