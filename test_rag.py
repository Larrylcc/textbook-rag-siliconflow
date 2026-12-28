import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from langchain_embed_siliconflow import SiliconFlowEmbeddings, build, chunks
from query_local_db_siliconflow import fuse, location, open_index, retrieve
from siliconflow import DEFAULT_MODEL, SiliconFlow


class Tests(unittest.TestCase):
    def setUp(self):
        self.api = SiliconFlow("dummy")
        self.api.model = DEFAULT_MODEL
        self.api.post = Mock()

    def test_bundle(self):
        store = open_index(None)
        self.assertEqual(store.count(), 988)
        self.assertIn("回归测试", retrieve(store, "回归测试", 1)[0][0])
        self.assertEqual(retrieve(store, "xyzzyunmatchedterm", 2), [])
        sample = store.get(limit=1, include=["embeddings", "documents"])
        self.api.post.side_effect = [
            {"data": [{"index": 0, "embedding": sample["embeddings"][0].tolist()}]},
            {"results": [{"index": 1}, {"index": 0}]},
            {"choices": [{"message": {"content": "见教材 [2]"}}]},
        ]
        hits = retrieve(store, "xyzzyunmatchedterm", 2, self.api)
        self.assertEqual(hits[1][0], sample["documents"][0])
        self.assertEqual(
            self.api.answer("问题", [doc for doc, _ in hits]), "见教材 [2]"
        )
        self.assertEqual(
            [c.args[0] for c in self.api.post.call_args_list],
            ["embeddings", "rerank", "chat/completions"],
        )

    def test_bad_results(self):
        for vector in [[0.0] * 1024, [1], [float("nan")] * 1024]:
            self.api.post.return_value = {"data": [{"index": 0, "embedding": vector}]}
            with self.assertRaises(ValueError):
                self.api.embed(["a"])
        self.api.post.return_value = {"results": [{"index": 0}, {"index": 0}]}
        with self.assertRaises(ValueError):
            self.api.rerank("q", ["a", "b"], 2)
        for answer in ["没有引用", "错误 [2]", "错误 [0]"]:
            self.api.post.return_value = {"choices": [{"message": {"content": answer}}]}
            with self.assertRaises(ValueError):
                self.api.answer("q", ["a"])

    def test_legacy_embedding_order(self):
        api = SiliconFlowEmbeddings("dummy", model_name="test")
        api.post = Mock(
            return_value={
                "data": [{"index": 1, "embedding": [1]}, {"index": 0, "embedding": [2]}]
            }
        )
        self.assertEqual(api.embed_documents(["a", "b"]), [[2], [1]])

    def test_fusion_and_pages(self):
        self.assertEqual(fuse(["a", "b"], ["c", "b"])[0], "b")
        self.assertEqual(location({"source": "a", "page": -16}), "a · PDF 第 1 页")
        self.assertIn(
            "教材第 3 页", location({"source": "a", "page": 3, "pdf_page": 4})
        )

    @patch("langchain_embed_siliconflow.PdfReader")
    def test_chunking_and_failure(self, reader):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "test.pdf").touch()
            reader.return_value.pages = [Mock(extract_text=lambda: "字" * 501)]
            blocks = list(chunks(folder, 0))
            self.assertEqual([len(doc) for doc, _ in blocks], [500, 101])
            self.api.post.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                build(folder, folder / "index", 0, self.api)
            self.assertFalse((folder / "index").exists())

    def test_custom_store(self):
        # Use a separate process to release Chroma file handles on Windows.
        with TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    """
import sys
from unittest.mock import Mock
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from query_local_db_siliconflow import open_index,retrieve,Path
from langchain_embed_siliconflow import build
target=Path(sys.argv[1])/'db'
writer=PdfWriter()
page=writer.add_blank_page(width=300,height=300)
font=DictionaryObject({NameObject('/Type'):NameObject('/Font'), NameObject('/Subtype'):NameObject('/Type1'), NameObject('/BaseFont'):NameObject('/Helvetica')})
page[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):font})})
stream=DecodedStreamObject()
stream.set_data(b'BT /F1 12 Tf 20 20 Td (unit test) Tj ET')
page[NameObject('/Contents')]=stream
writer.write(target.parent/'sample.pdf')
api=Mock(model='test',embed=Mock(return_value=[[1.,2.]]))
build(target.parent,target,0,api)
store=open_index(target)
assert retrieve(store,'unit',1)[0][0]=='unit test'
assert retrieve(store,'unit',1,api,False)[0][0]=='unit test'
api.model='different'
try:
    retrieve(store,'unit',1,api)
except ValueError:
    pass
else:
    raise AssertionError('model mismatch ignored')
""",
                    tmp,
                ],
                check=True,
            )


if __name__ == "__main__":
    unittest.main()
