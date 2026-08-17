from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader,
)
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)


# =========================================================
# 项目路径
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config.settings import (  # noqa: E402
    Settings,
    get_settings,
)


# =========================================================
# 命令行参数
# =========================================================

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "构建FeO烧结机理文献Chroma向量库"
        )
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "只检查PDF和文献清单，"
            "不调用Embedding接口"
        ),
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
        help=(
            "删除同名Chroma集合后重新构建"
        ),
    )

    return parser.parse_args()


# =========================================================
# 文献清单
# =========================================================

def load_source_manifest(
    manifest_path: Path,
) -> list[dict[str, Any]]:
    """读取并校验文献清单。"""

    if not manifest_path.exists():
        raise FileNotFoundError(
            "没有找到文献清单：\n"
            f"{manifest_path}"
        )

    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    sources = manifest.get("sources")

    if not isinstance(sources, list):
        raise ValueError(
            "source_manifest.json中"
            "缺少sources列表"
        )

    if not sources:
        raise ValueError(
            "source_manifest.json中的"
            "sources列表为空"
        )

    source_ids: list[str] = []

    for source in sources:
        required_keys = {
            "source_id",
            "title",
            "doi",
            "mapped_rules",
            "topics",
        }

        missing_keys = (
            required_keys - set(source)
        )

        if missing_keys:
            raise ValueError(
                f"文献记录缺少字段："
                f"{sorted(missing_keys)}"
            )

        source_ids.append(
            source["source_id"]
        )

    duplicate_source_ids = {
        source_id
        for source_id in source_ids
        if source_ids.count(source_id) > 1
    }

    if duplicate_source_ids:
        raise ValueError(
            "source_id存在重复："
            f"{sorted(duplicate_source_ids)}"
        )

    return sources


def find_pdf_for_source(
    papers_directory: Path,
    source_id: str,
) -> Path:
    """
    根据source_id查找PDF。

    要求PDF文件名严格为：
        source_id.pdf
    """

    pdf_path = (
        papers_directory
        / f"{source_id}.pdf"
    )

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"没有找到{source_id}对应PDF：\n"
            f"{pdf_path}"
        )

    return pdf_path


def calculate_sha256(
    file_path: Path,
) -> str:
    """计算PDF文件哈希。"""

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


# =========================================================
# PDF文本处理
# =========================================================

def clean_page_text(text: str) -> str:
    """
    对PDF页面文本进行轻量清理。

    当前只处理明显的空白问题，
    不擅自删除论文正文。
    """

    if not text:
        return ""

    # 合并单词被换行连字符拆开的情况
    text = re.sub(
        r"([A-Za-z])-\s*\n\s*([A-Za-z])",
        r"\1\2",
        text,
    )

    # 普通换行转换为空格
    text = re.sub(
        r"\s*\n\s*",
        " ",
        text,
    )

    # 合并连续空格
    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    return text.strip()


def build_source_documents(
    source: dict[str, Any],
    pdf_path: Path,
    text_splitter: RecursiveCharacterTextSplitter,
) -> list[Document]:
    """
    读取一篇PDF并生成带元数据的文本块。

    对应多个规则的论文会为每个rule_id生成一份文本块，
    以便后续使用rule_id精确过滤。
    """

    loader = PyPDFLoader(
        str(pdf_path)
    )

    page_documents = loader.load()

    if not page_documents:
        raise ValueError(
            f"PDF未提取到页面：{pdf_path}"
        )

    source_documents: list[Document] = []

    mapped_rules = source[
        "mapped_rules"
    ]

    if not mapped_rules:
        raise ValueError(
            f"{source['source_id']}"
            "没有配置mapped_rules"
        )

    topics_text = "|".join(
        str(topic)
        for topic in source.get(
            "topics",
            [],
        )
    )

    authors_text = "|".join(
        str(author)
        for author in source.get(
            "authors",
            [],
        )
    )

    applicability_limits_text = (
        "|".join(
            str(limit)
            for limit in source.get(
                "applicability_limits_zh",
                [],
            )
        )
    )

    for page_document in page_documents:
        cleaned_text = clean_page_text(
            page_document.page_content
        )

        if len(cleaned_text) < 80:
            # 过短页面通常没有有效正文
            continue

        # PyPDFLoader的page一般从0开始
        page_number = int(
            page_document.metadata.get(
                "page",
                0,
            )
        ) + 1

        page_chunks = (
            text_splitter.split_text(
                cleaned_text
            )
        )

        for chunk_index, chunk_text in enumerate(
            page_chunks
        ):
            if len(chunk_text.strip()) < 80:
                continue

            for rule_id in mapped_rules:
                metadata = {
                    "source_id":
                        source["source_id"],

                    "title":
                        source["title"],

                    "doi":
                        source["doi"],

                    "year":
                        int(source["year"]),

                    "journal":
                        source["journal"],

                    "rule_id":
                        str(rule_id),

                    "topics":
                        topics_text,

                    "authors":
                        authors_text,

                    "page":
                        page_number,

                    "chunk_index":
                        chunk_index,

                    "pdf_file":
                        pdf_path.name,

                    "evidence_type":
                        str(
                            source.get(
                                "evidence_type",
                                "",
                            )
                        ),

                    "applicability_limits":
                        applicability_limits_text,
                }

                source_documents.append(
                    Document(
                        page_content=chunk_text,
                        metadata=metadata,
                    )
                )

    return source_documents


# =========================================================
# Chroma操作
# =========================================================


def build_embedding_model(settings):
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        check_embedding_ctx_length=False,
        model_kwargs={
            "encoding_format": "float"
        },
    )

def build_document_id(
    document: Document,
) -> str:
    """
    根据来源和文本生成稳定ID。

    相同文献使用相同切分参数重新构建时，
    文本块ID保持稳定。
    """

    identity_text = "|".join([
        str(
            document.metadata[
                "source_id"
            ]
        ),
        str(
            document.metadata[
                "rule_id"
            ]
        ),
        str(
            document.metadata[
                "page"
            ]
        ),
        str(
            document.metadata[
                "chunk_index"
            ]
        ),
        document.page_content,
    ])

    return hashlib.sha256(
        identity_text.encode("utf-8")
    ).hexdigest()


def create_vector_store(
    settings: Settings,
    embeddings: OpenAIEmbeddings,
    rebuild: bool,
) -> Chroma:
    """创建或打开本地Chroma集合。"""

    settings.vector_store_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    vector_store = Chroma(
        collection_name=(
            settings.chroma_collection_name
        ),
        embedding_function=embeddings,
        persist_directory=str(
            settings.vector_store_directory
        ),
    )

    existing_count = (
        vector_store._collection.count()
    )

    if existing_count > 0:
        if not rebuild:
            raise RuntimeError(
                "Chroma集合中已经存在"
                f"{existing_count}条记录。\n"
                "如果确认需要重新构建，请运行：\n"
                "python scripts/"
                "build_vector_store.py --rebuild"
            )

        vector_store.delete_collection()

        vector_store = Chroma(
            collection_name=(
                settings.chroma_collection_name
            ),
            embedding_function=embeddings,
            persist_directory=str(
                settings.vector_store_directory
            ),
        )

    return vector_store


def add_documents_in_batches(
    vector_store: Chroma,
    documents: list[Document],
    batch_size: int = 64,
) -> None:
    """
    分批调用Embedding接口并写入Chroma。

    分批可以避免单次请求文本过多。
    """

    total = len(documents)

    for start in range(
        0,
        total,
        batch_size,
    ):
        end = min(
            start + batch_size,
            total,
        )

        batch_documents = documents[
            start:end
        ]

        batch_ids = [
            build_document_id(document)
            for document
            in batch_documents
        ]

        vector_store.add_documents(
            documents=batch_documents,
            ids=batch_ids,
        )

        print(
            f"已写入：{end}/{total}"
        )


# =========================================================
# 主流程
# =========================================================

def main() -> None:
    arguments = parse_arguments()

    settings = get_settings()

    print("=" * 70)
    print("FeO烧结机理知识库构建")
    print("=" * 70)

    print(
        f"PDF目录："
        f"{settings.papers_directory}"
    )

    print(
        f"文献清单："
        f"{settings.source_manifest_path}"
    )

    print(
        f"向量库目录："
        f"{settings.vector_store_directory}"
    )

    print(
        f"Embedding模型："
        f"{settings.embedding_model}"
    )

    sources = load_source_manifest(
        settings.source_manifest_path
    )

    text_splitter = (
        RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=(
                settings.chunk_overlap
            ),
            separators=[
                "\n\n",
                "\n",
                ". ",
                "; ",
                ", ",
                " ",
                "",
            ],
        )
    )

    all_documents: list[Document] = []

    source_summary: list[
        dict[str, Any]
    ] = []

    for source in sources:
        source_id = source[
            "source_id"
        ]

        pdf_path = find_pdf_for_source(
            settings.papers_directory,
            source_id,
        )

        pdf_hash = calculate_sha256(
            pdf_path
        )

        documents = (
            build_source_documents(
                source=source,
                pdf_path=pdf_path,
                text_splitter=(
                    text_splitter
                ),
            )
        )

        source_summary.append({
            "source_id": source_id,
            "pdf_file": pdf_path.name,
            "pdf_size_mb": round(
                pdf_path.stat().st_size
                / 1024
                / 1024,
                4,
            ),
            "pdf_sha256": pdf_hash,
            "document_count": len(
                documents
            ),
            "mapped_rules": source[
                "mapped_rules"
            ],
        })

        all_documents.extend(
            documents
        )

        print(
            f"{source_id}: "
            f"{len(documents)}个规则化文本块"
        )

    if not all_documents:
        raise RuntimeError(
            "没有生成任何可入库文本块"
        )

    print("\n" + "=" * 70)
    print("解析汇总")
    print("=" * 70)

    print(
        f"文献数量：{len(sources)}"
    )

    print(
        f"待写入文本块总数："
        f"{len(all_documents)}"
    )

    # 检查每条规则是否都有文献
    rule_ids = {
        document.metadata[
            "rule_id"
        ]
        for document
        in all_documents
    }

    expected_rule_ids = {
        "M001",
        "M002",
        "M003",
        "M004",
        "M005",
    }

    missing_rule_ids = (
        expected_rule_ids - rule_ids
    )

    if missing_rule_ids:
        raise ValueError(
            "以下规则没有对应文献片段："
            f"{sorted(missing_rule_ids)}"
        )

    for item in source_summary:
        print(
            f"- {item['source_id']}: "
            f"{item['document_count']}块，"
            f"规则={item['mapped_rules']}"
        )

    if arguments.check_only:
        print(
            "\n检查完成。"
            "未调用Embedding接口，"
            "未写入Chroma。"
        )
        return

    embeddings = build_embedding_model(
        settings
    )

    # 先发送一条短文本，
    # 检查Embedding地址、密钥和模型名称。
    print("\n正在检查Embedding接口……")

    test_vector = embeddings.embed_query(
        "iron ore sintering FeO"
    )

    if not test_vector:
        raise RuntimeError(
            "Embedding接口返回空向量"
        )

    print(
        f"Embedding接口正常，"
        f"向量维度：{len(test_vector)}"
    )

    vector_store = create_vector_store(
        settings=settings,
        embeddings=embeddings,
        rebuild=arguments.rebuild,
    )

    print("\n开始写入Chroma……")

    add_documents_in_batches(
        vector_store=vector_store,
        documents=all_documents,
        batch_size=64,
    )

    final_count = (
        vector_store._collection.count()
    )

    if final_count != len(
        all_documents
    ):
        raise RuntimeError(
            "Chroma记录数量与"
            "文本块数量不一致："
            f"{final_count} != "
            f"{len(all_documents)}"
        )

    print("\n" + "=" * 70)
    print("知识库构建完成")
    print("=" * 70)

    print(
        f"Chroma记录数：{final_count}"
    )

    print(
        f"保存目录："
        f"{settings.vector_store_directory}"
    )


if __name__ == "__main__":
    main()