from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from services.mechanism_retriever import MechanismRetriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description="查询FeO烧结机理知识库"
    )

    parser.add_argument(
        "--query",
        required=True,
        help="需要检索的机理问题",
    )

    parser.add_argument(
        "--rule-id",
        default=None,
        help="可选规则编号，例如M001或M003",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="返回文献片段数量，默认4",
    )

    args = parser.parse_args()

    retriever = MechanismRetriever()

    result = retriever.retrieve(
        query=args.query,
        rule_id=args.rule_id,
        k=args.k,
    )

    print(
        json.dumps(
            result.model_dump(),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()