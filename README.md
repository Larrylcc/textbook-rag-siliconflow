# 教材智能问答 · Textbook RAG

用中文问题检索《软件工程导论》第 6 版，查看答案引用的教材原文和页码。也可以用自己的 PDF 建库。

- **本地检索**使用 BM25，无需 API Key。仓库自带 988 个教材片段和 Chroma 索引。
- **在线问答**将 BM25 和向量搜索的结果合并，用 SiliconFlow 重排序，再生成带编号引用的中文答案。

## 先试一次离线检索

使用 Python 3.12，在项目根目录运行。以下命令适用于 Windows PowerShell。

```powershell
git clone https://github.com/Larrylcc/textbook-rag-siliconflow.git
cd textbook-rag-siliconflow
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python query_local_db_siliconflow.py "回归测试" --offline -k 1
```

macOS / Linux 请用 `python3.12 -m venv .venv` 创建环境，再用 `source .venv/bin/activate` 激活。

首次查询会把随仓提供的 `local_pdf_chroma_db_sf` 复制到 `.rag/bundled`，让 Chroma 在副本上进行格式迁移。原始索引保持不变。示例问题的首条命中位置如下，后面会显示教材原文。

```text
[1] textbook/软件工程导论-第6版.pdf · PDF 第 177 页 · 教材第 160 页
```

这里的文件名来自建库时的元数据，原始 PDF 不随仓库提供。旧索引按 17 页前置内容换算页码，前置页只显示 PDF 页码。

## 在线问答

在 [SiliconFlow](https://cloud.siliconflow.cn/) 获取 API Key。复制配置文件，在本地 `.env` 中填写 `SILICON_API_KEY`。已有配置时直接编辑即可。

```powershell
Copy-Item .env.example .env
python query_local_db_siliconflow.py "回归测试的目的是什么？"
```

答案中的 `[1]`、`[2]` 对应下方同编号的来源、页码和原文。程序检查编号是否在范围内，引用是否真正支持结论仍需对照原文。

| 命令选项 | 功能 | 发送给 SiliconFlow 的数据 |
| --- | --- | --- |
| `--offline` | 本地 BM25 | 无 |
| `--search-only --no-rerank` | 混合检索 | 问题 |
| `--search-only` | 混合检索和重排序 | 问题、候选片段 |
| `--no-rerank` | 混合检索和生成 | 问题、选中的片段 |
| 默认 | 混合检索、重排序和生成 | 问题、候选片段和生成上下文 |

`-k` 控制返回片段数，范围 1–10，默认 5。在线调用可能产生费用，请查看[模型价格](https://www.siliconflow.cn/pricing)。请勿提交密钥或上传未经授权的文档。

### 检索过程

1. 将连续中文按相邻双字切分，保留英文单词和数字，用 BM25Plus 计算关键词相关性。
2. 使用 `BAAI/bge-large-zh-v1.5` 嵌入问题，在 Chroma 集合 `sf_pdf_documents_collection` 中搜索向量。
3. 两路分别最多取 `max(16, 3 × k)` 条，按文档 ID 去重，用倒数排名融合（RRF）累加每路的 `1 / (60 + 排名)`。
4. 将融合后的候选交给 `BAAI/bge-reranker-v2-m3` 重排序，取前 k 条交给 `Qwen/Qwen3-8B` 生成回答。

可在 `.env` 修改 `RERANK_MODEL` 和 `CHAT_MODEL`。如果模型不可用，请检查账号权限及模型名称，或先用对应选项跳过该步骤。切换 `EMBED_MODEL` 必须重新建库，随仓索引仅配合默认嵌入模型使用。

## 用自己的 PDF 建库

将带文本层的 PDF 放入 `textbook/`。扫描件请先做 OCR。建库会把提取出的全部文本分批发送到嵌入接口，向量和原文保存在本地。

```powershell
python langchain_embed_siliconflow.py --folder textbook --db .rag/my-book --page-offset 0
python query_local_db_siliconflow.py "这本书如何定义软件质量？" --db .rag/my-book
```

- 每页按 500 个字符分块，相邻块重叠 100 个字符。教材页码等于 PDF 页码减去 `--page-offset`。如果正文第一页在 PDF 第 18 页，偏移量填 17。不同偏移量的教材建议分开建库。
- 建库默认写入 `.rag/custom`，查询自己的库时记得指定 `--db .rag/custom`。省略查询路径会读取随仓教材。
- 目标目录必须是新路径。嵌入请求失败或向量无效时会停止，不写入全零向量。若磁盘写入中断，请换新目录重建。
- 适合单本教材等小型数据集。建库时向量暂存在内存中，查询时重新构建 BM25 索引。

## 开发和测试

保留了原来的两个脚本入口及 `SiliconFlowEmbeddings` 的同步查询和批量嵌入方法。新版直接使用 pypdf 和 Chroma Python SDK，不再要求安装 LangChain。建议从新的虚拟环境开始。

```bash
python -m unittest -v
```

测试使用真实的本地 Chroma 库和模拟的 API 响应，不需要密钥。修改直接依赖 `requirements.in` 后，可用 `uv pip compile requirements.in --universal -o requirements.txt` 更新锁定版本，并在干净环境中重新运行测试。
