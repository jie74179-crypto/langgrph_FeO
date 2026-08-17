import json

import pytest

from services.mechanism_retriever import MechanismRetriever


@pytest.fixture(scope="module")
def retriever() -> MechanismRetriever:
    return MechanismRetriever()


@pytest.fixture(scope="module")
def general_result(retriever: MechanismRetriever):
    return retriever.retrieve(
        query=(
            "水分和生石灰如何影响铁矿粉制粒及"
            "烧结料层透气性？"
        ),
        k=4,
    )


def test_vector_store_loads(
    retriever: MechanismRetriever,
):
    assert retriever.count == 347


def test_general_retrieval(
    general_result,
):
    assert general_result.retrieved_count > 0
    assert general_result.retrieved_count <= 4

    for evidence in general_result.evidences:
        assert evidence.content.strip()
        assert evidence.source_id != "unknown"


def test_rule_filtered_retrieval(
    retriever: MechanismRetriever,
):
    result = retriever.retrieve(
        query=(
            "焦粉、还原气氛和一氧化碳"
            "为什么可能导致烧结矿FeO升高？"
        ),
        rule_id="M003",
        k=3,
    )

    assert result.retrieved_count > 0

    for evidence in result.evidences:
        assert "M003" in evidence.rule_ids


def test_result_is_json_serializable(
    general_result,
):
    output = general_result.model_dump()

    serialized = json.dumps(
        output,
        ensure_ascii=False,
    )

    assert serialized


def test_empty_query_rejected(
    retriever: MechanismRetriever,
):
    with pytest.raises(
        ValueError,
        match="检索问题不能为空",
    ):
        retriever.retrieve(
            query="   ",
            k=3,
        )