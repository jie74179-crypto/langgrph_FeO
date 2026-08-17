from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from config.settings import get_settings
from schemas.results import (
    MechanismEvidence,
    MechanismRetrievalResult,
)


class MechanismRetriever:
    """
    FeO烧结机理知识检索服务。

    功能：
    1. 加载已经构建的Chroma向量库；
    2. 将用户问题转换为向量；
    3. 检索语义相近的文献片段；
    4. 支持根据规则编号筛选文献；
    5. 返回可追溯、可序列化的结构化结果。
    """

    def __init__(self) -> None:
        settings = get_settings()

        collection_name = getattr(
            settings,
            "chroma_collection_name",
            None,
        )

        if collection_name is None:
            collection_name = getattr(
                settings,
                "collection_name",
                None,
            )

        if not collection_name:
            raise ValueError(
                "settings.py中未配置Chroma collection名称"
            )

        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            check_embedding_ctx_length=False,
            model_kwargs={
                "encoding_format": "float",
            },
        )

        self.vector_store = Chroma(
            collection_name=collection_name,
            persist_directory=str(
                settings.vector_store_directory
            ),
            embedding_function=embeddings,
        )

        if self.count == 0:
            raise RuntimeError(
                "Chroma向量库为空，请先运行"
                " scripts/build_vector_store.py"
            )

    @property
    def count(self) -> int:
        """返回当前Chroma collection中的记录数。"""
        return int(self.vector_store._collection.count())

    @staticmethod
    def _to_optional_int(value: Any) -> int | None:
        if value is None:
            return None

        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _metadata_value(
        metadata: dict[str, Any],
        *candidate_keys: str,
    ) -> str | None:
        """
        兼容不同版本构建脚本使用的元数据字段名。
        """

        for key in candidate_keys:
            value = metadata.get(key)

            if value is not None and str(value).strip():
                return str(value)

        return None

    def retrieve(
        self,
        query: str,
        rule_id: str | None = None,
        k: int = 4,
    ) -> MechanismRetrievalResult:
        """
        检索与问题相关的烧结机理文献片段。

        Parameters
        ----------
        query:
            用户问题或需要解释的烧结现象。

        rule_id:
            可选规则编号，例如M001、M003。
            提供后只检索与该规则关联的文献块。

        k:
            最终返回的文献证据数量。
        """

        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("检索问题不能为空")

        if not 1 <= k <= 10:
            raise ValueError("k必须位于1至10之间")

        cleaned_rule_id = None

        if rule_id is not None:
            cleaned_rule_id = rule_id.strip().upper()

            if not cleaned_rule_id:
                cleaned_rule_id = None

        search_filter = None

        if cleaned_rule_id is not None:
            search_filter = {
                "rule_id": cleaned_rule_id,
            }

        # 未指定规则时扩大候选数量，用于消除跨规则重复文本。
        candidate_k = k if search_filter else min(k * 4, 40)

        search_results = (
            self.vector_store.similarity_search_with_score(
                query=cleaned_query,
                k=candidate_k,
                filter=search_filter,
            )
        )

        grouped_results: dict[
            tuple[str, int | None, str],
            dict[str, Any],
        ] = {}

        for document, score in search_results:
            metadata = dict(document.metadata or {})

            source_id = self._metadata_value(
                metadata,
                "source_id",
                "paper_id",
                "source",
            ) or "unknown"

            source_title = self._metadata_value(
                metadata,
                "title",
                "source_title",
                "paper_title",
            )

            page = self._to_optional_int(
                metadata.get("page")
            )

            current_rule_id = self._metadata_value(
                metadata,
                "rule_id",
            )

            mechanism_topic = self._metadata_value(
                metadata,
                "mechanism_topic",
                "topic",
            )

            content = document.page_content.strip()

            deduplication_key = (
                source_id,
                page,
                content,
            )

            if deduplication_key not in grouped_results:
                grouped_results[deduplication_key] = {
                    "content": content,
                    "distance": float(score),
                    "source_id": source_id,
                    "source_title": source_title,
                    "page": page,
                    "rule_ids": [],
                    "mechanism_topic": mechanism_topic,
                }

            record = grouped_results[deduplication_key]

            if float(score) < record["distance"]:
                record["distance"] = float(score)

            if (
                current_rule_id
                and current_rule_id not in record["rule_ids"]
            ):
                record["rule_ids"].append(current_rule_id)

        sorted_results = sorted(
            grouped_results.values(),
            key=lambda item: item["distance"],
        )[:k]

        evidences = [
            MechanismEvidence(
                rank=index,
                **record,
            )
            for index, record in enumerate(
                sorted_results,
                start=1,
            )
        ]

        return MechanismRetrievalResult(
            query=cleaned_query,
            rule_id=cleaned_rule_id,
            requested_k=k,
            retrieved_count=len(evidences),
            evidences=evidences,
        )


def mechanism_retriever(
    query: str,
    rule_id: str | None = None,
    k: int = 4,
) -> dict[str, Any]:
    """
    后续提供给LangGraph节点调用的工具函数。
    """

    service = MechanismRetriever()

    result = service.retrieve(
        query=query,
        rule_id=rule_id,
        k=k,
    )

    return result.model_dump()