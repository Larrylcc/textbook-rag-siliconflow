"""Textbook retrieval and source-grounded answers."""

import argparse
import re
import shutil
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from rank_bm25 import BM25Plus

from langchain_embed_siliconflow import COLLECTION, client
from siliconflow import DEFAULT_MODEL, SiliconFlow

ROOT = Path(__file__).resolve().parent
BUNDLED = ROOT / "local_pdf_chroma_db_sf"


def open_index(path):
    if path is None or path.resolve() == BUNDLED:
        path = ROOT / ".rag/bundled"
        if not path.exists():
            shutil.copytree(BUNDLED, path)
    if not (path / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"找不到索引 {path}")
    store = client(path).get_collection(COLLECTION, embedding_function=None)
    config = store.metadata or {}
    if not store.count() or store.count() != config.get("expected_count", 988):
        raise ValueError("索引为空或不完整，请检查数据目录")
    return store


def tokens(text):
    for term in re.findall(r"[\u3400-\u9fff]+|[a-z0-9_]+", text.lower()):
        if term.isascii() or len(term) == 1:
            yield term
        else:
            yield from (term[i : i + 2] for i in range(len(term) - 1))


def fuse(*rankings):
    scores = Counter()
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] += 1 / (60 + rank)
    return [item for item, _ in scores.most_common()]


def retrieve(store, question, k, api=None, rerank=True):
    data = store.get(include=["documents", "metadatas"])
    docs = dict(zip(data["ids"], zip(data["documents"], data["metadatas"])))
    limit = min(len(docs), max(16, k * 3))
    corpus = [list(tokens(doc)) for doc in data["documents"]]
    lexical = []
    if any(corpus):
        scores = BM25Plus(corpus, delta=0).get_scores(list(tokens(question)))
        lexical = [data["ids"][i] for i in (-scores).argsort() if scores[i] > 0][:limit]
    if api is None:
        return [docs[i] for i in lexical[:k]]
    if api.model != (store.metadata or {}).get("embed_model", DEFAULT_MODEL):
        raise ValueError("EMBED_MODEL 与建库模型不一致")
    dense = store.query(
        query_embeddings=api.embed([question]), n_results=limit, include=[]
    )["ids"][0]
    candidates = [docs[i] for i in fuse(dense, lexical)[:limit]]
    if rerank and candidates:
        order = api.rerank(
            question, [doc for doc, _ in candidates], min(k, len(candidates))
        )
        return [candidates[i] for i in order]
    return candidates[:k]


def location(meta):
    page = meta["page"]
    pdf = meta.get("pdf_page", page + 17)  # bundled index has 17 front-matter pages
    source = meta["source"].replace("\\", "/")
    return f"{source} · PDF 第 {pdf} 页" + (f" · 教材第 {page} 页" if page > 0 else "")


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="教材混合检索与带引用问答")
    parser.add_argument("question", nargs="?", default="解释面向对象设计")
    parser.add_argument("--db", type=Path)
    parser.add_argument("-k", type=int, default=5, choices=range(1, 11))
    parser.add_argument("--offline", action="store_true", help="仅本地 BM25 检索")
    parser.add_argument("--search-only", action="store_true", help="跳过生成")
    parser.add_argument("--no-rerank", action="store_true", help="跳过重排序")
    args = parser.parse_args()
    try:
        if not args.question.strip():
            raise ValueError("问题不能为空")
        api = None if args.offline else SiliconFlow()
        hits = retrieve(
            open_index(args.db), args.question, args.k, api, not args.no_rerank
        )
        if not hits:
            print("没有匹配的教材片段")
            return
        if api and not args.search_only:
            print(api.answer(args.question, [doc for doc, _ in hits]))
        for i, (doc, meta) in enumerate(hits, 1):
            print(f"\n[{i}] {location(meta)}\n{doc}")
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
        parser.exit(1, f"查询失败：{exc}\n")


if __name__ == "__main__":
    main()
