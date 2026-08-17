from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENV_PATH = PROJECT_ROOT / ".env"


# 从项目根目录读取.env
load_dotenv(
    dotenv_path=ENV_PATH,
    override=False,
)


@dataclass(frozen=True)
class Settings:
    """
    项目的统一配置。

    frozen=True表示配置对象创建后不能被修改。
    """

    project_root: Path

    papers_directory: Path
    source_manifest_path: Path
    vector_store_directory: Path

    embedding_api_key: str
    embedding_base_url: str
    embedding_model: str

    chroma_collection_name: str

    chunk_size: int
    chunk_overlap: int


def get_required_environment_variable(
    variable_name: str,
) -> str:
    """
    读取必须存在的环境变量。

    如果环境变量不存在，立即报告明确错误。
    """

    value = os.getenv(
        variable_name,
        "",
    ).strip()

    if not value:
        raise ValueError(
            f"环境变量{variable_name}未配置。"
            f"请检查项目根目录下的.env文件。"
        )

    return value


def get_settings() -> Settings:
    """创建项目配置对象。"""

    return Settings(
        project_root=PROJECT_ROOT,

        papers_directory=(
            PROJECT_ROOT
            / "knowledge_base"
            / "papers"
        ),

        source_manifest_path=(
            PROJECT_ROOT
            / "knowledge_base"
            / "source_manifest.json"
        ),

        vector_store_directory=(
            PROJECT_ROOT
            / "knowledge_base"
            / "vector_store"
        ),

        embedding_api_key=(
            get_required_environment_variable(
                "EMBEDDING_API_FREE"
            )
        ),

        embedding_base_url=(
            get_required_environment_variable(
                "EMBEDDING_URL_FREE"
            )
        ),

        embedding_model=(
            get_required_environment_variable(
                "EMBED_MODEL_NAME"
            )
        ),

        chroma_collection_name=(
            "feo_sintering_mechanism"
        ),

        # 这里的单位是字符，不是token。
        # 先采用适合短篇英文论文的原型配置。
        chunk_size=1600,
        chunk_overlap=200,
    )