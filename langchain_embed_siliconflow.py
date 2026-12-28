"""Build a new persistent Chroma collection without touching the bundled one."""

import argparse
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader

from siliconflow import DEFAULT_MODEL, SiliconFlow

COLLECTION = "sf_pdf_documents_collection"


class SiliconFlowEmbeddings(SiliconFlow):
    """Preserve the original embed_query and embed_documents interface."""

    def __init__(
        self,
        api_key,
        model_name=DEFAULT_MODEL,
        api_base_url="https://api.siliconflow.cn/v1",
        batch_size=4,
        request_timeout=60,
    ):
        super().__init__(api_key, api_base_url, request_timeout)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model = model_name
        self.batch_size = batch_size

    def embed_documents(self, texts):
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self.embed(texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text):
        return self.embed([text])[0]


def chunks(folder, offset):
    for pdf in sorted(folder.rglob("*")):
        if not pdf.is_file() or pdf.suffix.lower() != ".pdf":
            continue
        for number, page in enumerate(PdfReader(pdf).pages, 1):
            text = (page.extract_text() or "").strip()
            for start in range(0, len(text), 400):
                block = text[start : start + 500].strip()
                if block:
                    yield (
                        block,
                        {
                            "source": pdf.relative_to(folder).as_posix(),
                            "pdf_page": number,
                            "page": number - offset,
                        },
                    )
                if start + 500 >= len(text):
                    break


def client(path):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=str(path.resolve()), settings=Settings(anonymized_telemetry=False)
    )


def build(folder, target, offset, api):
    if target.exists():
        raise FileExistsError("目标目录已存在，请换一个新的 --db 路径")
    items = list(chunks(folder, offset))
    if not items:
        raise ValueError("没有提取到 PDF 文本，请检查目录或先对扫描件做 OCR")
    # Obtain all vectors first. A failed request must not leave a partial index.
    texts, metadata = zip(*items)
    vectors = []
    for start in range(0, len(items), 4):
        vectors.extend(api.embed(list(texts[start : start + 4])))
    if len({len(v) for v in vectors}) != 1:
        raise ValueError("不同批次的向量维度不一致")
    target.mkdir(parents=True)
    store = client(target).create_collection(
        COLLECTION,
        embedding_function=None,
        metadata={"embed_model": api.model, "expected_count": len(items)},
    )
    for start in range(0, len(items), 256):
        end = min(start + 256, len(items))
        store.add(
            ids=[str(i) for i in range(start, end)],
            embeddings=vectors[start:end],
            documents=list(texts[start:end]),
            metadatas=list(metadata[start:end]),
        )
    print(f"已写入 {store.count()} 个片段到 {target}")


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description="从 PDF 新建教材索引")
    parser.add_argument("--folder", type=Path, default=Path("textbook"))
    parser.add_argument("--db", type=Path, default=Path(".rag/custom"))
    parser.add_argument("--page-offset", type=int, default=0)
    args = parser.parse_args()
    try:
        build(args.folder, args.db, args.page_offset, SiliconFlow())
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
        parser.exit(1, f"建库失败：{exc}\n")
