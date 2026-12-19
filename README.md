# semantica 体验项目：KG → GraphRAG → Ontology 三层演示

用 [semantica](https://pypi.org/project/semantica/) 0.7.0 以《西游记》为语料，
递进演示知识工程的三个层次，用于分享讲解 **ontology 与知识图谱 / GraphRAG
的不同之处**：

| 层次 | 脚本 | 做什么 | 是否需要 API Key |
|---|---|---|---|
| 知识图谱 + GraphRAG | `xiyouji.py` | 文档 → 分块 → LLM 抽取人物关系 → 别名归并 → 图谱构建/分析 → 检索增强问答 | 是（抽取、归并、嵌入、问答均走 API） |
| Ontology 推理 | `ontology_demo.py` | 规则 → 推导隐性事实（带证明链）→ 执行动作（写回图谱/任务卡/飞书告警），基于 v26.10.19 快照 | 否（纯本地符号推理） |

一句话区分：**KG 存事实，GraphRAG 给答案，Ontology 懂规则——能推导、能证明、
可驱动动作。**

**分享演示顺序建议**（同一份语料递进，产物都在快照里，无需先 build）：

```bash
# 1. GraphRAG：检索 + LLM，输出文本答案
uv run xiyouji.py ask --artifacts data/v26.10.19 "孙悟空的师父是谁？"

# 2. Ontology：交互演示 规则→推理→证明链→动作（第 3 步现场喊「师父被白骨精
#    抓走了」，飞书群当场收到营救告警）
uv run ontology_demo.py -i

# 3. 呈现：浏览器打开推理写回后的交互图谱（找「营救任务」边）
xdg-open output/ontology_demo_kg.html
```

**语义判断全部交给 LLM，不使用规则类抽取**：实体识别、关系抽取、人物别名归并、
问答生成均为 `method="llm"`。规则方式在中文古典小说上效果很差：`pattern` 是英文
规则（大写词、日期/金额正则），中文前 3000 字实测 **0 实体**；spaCy
`zh_core_web_sm` 同一文本能出 74 个实体、但对古白话人名识别有限——这是全用
LLM 的实证依据。本地只保留非语义的确定性计算：文本清洗、分块、FAISS 检索。

向量化不用本地模型（本机访问不了 HuggingFace，fastembed 会**静默降级成 hash
伪向量**，详见「已知问题」#2），改走 OpenAI 兼容的 API embedding
（`qwen3.7-text-embedding-flash`，1024 维）。

---

## 1. 环境准备

- Python ≥ 3.12
- 依赖由 `pyproject.toml` 管理，**刻意不使用 `semantica[all]`**（原因见文末「依赖裁剪」）

```bash
uv sync
```

## 2. 配置 `.env`

项目根目录建 `.env`（参考 `.env.example`）：

```ini
MODEL_PROVIDER=openai
MODEL_NAME=...
BASE_URL=...            # OpenAI 兼容接口
API_KEY=sk-xxxxxxxx
EMBED_MODEL=qwen3.7-text-embedding-flash   # 可选，代码里有同名默认值
ENABLE_THINKING=0       # 可选，Qwen 思考模式：0=关（默认，快且省 token），1=开
FEISHU_HOOK_URL=        # 可选，飞书群机器人 webhook（ontology_demo 营救告警）
FEISHU_NOTIFY=孙悟空     # 可选，飞书告警通知名单（逗号分隔，默认孙悟空）
```

`MODEL_PROVIDER=openai` 即可对接阿里云 DashScope、DeepSeek 等兼容服务。
未配置 `API_KEY` 时脚本直接退出提示。

## 3. 目录结构

```
data/西游记.txt        主语料（约 67 万字符，100 回）
data/v26.10.19/        产物快照（392 人物/597 三元组，含向量索引与可视化，
                       配合 ask/chat 的 --artifacts 可直接推理和呈现，见目录内 README）
output/                运行产物（图谱 JSON/HTML、分析结果、向量索引、营救任务卡、日志；已 gitignore）
xiyouji.py             主脚本：抽取 + 图谱 + 问答（GraphRAG）
ontology_demo.py       本体推理演示：规则 → 推理 → 动作（吃 v26.10.19 快照）
rules/西游记.rules      本体规则库（TBox）：纯文本 DSL，ontology_demo 加载，可直接编辑
```

---

## 4. `xiyouji.py` 用法

### 4.1 构建人物关系图谱

```bash
uv run xiyouji.py build --chunks 100 --workers 6
tail -f output/build.log          # 另开终端实时看进度
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--chunks` | 100 | 参与 LLM 抽取的 chunk 数，在全文范围内**均匀采样**（覆盖 100 回） |
| `--workers` | 6 | 并发 LLM 请求数 |
| `--all` | 关 | 处理全部约 1260 个 chunk |
| `--no-alias` | 关 | 跳过 LLM 别名归并 |

处理流程（5 步）：

1. `FileIngestor` + `DocumentParser` 读取全文 → `TextCleaner` 清洗 → `TextSplitter` 递归分块（600 字符 / 50 重叠，按段落和句读切）
2. 每个采样 chunk 调两次 LLM：`NERExtractor(method="llm", entity_types=["PERSON"])` 抽人物，`RelationExtractor(method="llm")` 在给定实体上抽限定类型的人物关系（师徒/结义/收服/打败…共 31 类）
3. 三元组按 `(主语, 谓词, 宾语)` 计数去重后，**再调 LLM 做人物别名归并**：悟空 / 孙行者 / 齐天大圣 / 猴王 → 孙悟空，归并后重新聚合计数（失败自动降级为不归并，不中断流程）
4. `GraphBuilder(merge_entities=False)` 构图（去重/归一已由 LLM 完成，框架的模糊合并实测会把不同人物误并，故关闭）→ `GraphAnalyzer` 分析（图谱指标、连通分量、社区派系、度中心性核心人物排行）→ `JSONExporter` 导出 → `KGVisualizer` 生成可交互 HTML
5. 打印结果统计：人物频次、高频关系 TOP 15

**速度与 token 消耗**（qwen3.8-flash 实测，思考模式关）：

| 环节 | 耗时 | token 消耗 |
|---|---|---|
| 单 chunk 抽取（NER + RE 两次调用） | 2~4s | ~1.0k（输入 ~840 / 输出 ~180） |
| `build --chunks 100 --workers 6` 全程 | 约 2~3 分钟 | **约 11~16 万** |
| 同上、思考模式开（旧行为） | 约 25~40 分钟 | 约 40~70 万（reasoning 占输出的 70~95%） |
| 首次问答建索引（1260 chunk 嵌入，一次性） | ~2 分钟 | ~42 万 embedding token |
| 每问（检索 4 片段 + 图谱上下文 + 生成） | 5~10s | ~2.5~3k |

按 flash 档常见价位（输入 ~¥0.3/百万、输出 ~¥3/百万、embedding ~¥0.5/百万）粗算，
一次 100-chunk build 不足 ¥0.5，全文嵌入约 ¥0.2，单问约 ¥0.01；具体以你的资费为准。

产物：

| 文件 | 内容 |
|---|---|
| `output/xiyouji_triples.json` | 别名归并后、带出现次数的三元组列表（问答的图谱上下文来源） |
| `output/xiyouji_kg.json` | semantica 图谱导出 |
| `output/xiyouji_kg.html` | 浏览器打开的可视化网络图 |
| `output/xiyouji_analysis.json` | GraphAnalyzer 分析结果（指标/中心性/社区） |
| `output/xiyouji_vectors.npz` / `xiyouji_chunks.json` | 问答用的向量索引缓存 |

### 4.2 问答

```bash
uv run xiyouji.py ask "孙悟空的师父是谁？"
uv run xiyouji.py chat            # 交互式，输入 q 退出

# 直接用产物快照推理（无需 build，秒级命中缓存）：
uv run xiyouji.py ask --artifacts data/v26.10.19 "孙悟空的师父是谁？"
```

问答采用**双路召回**：问题向量在 FAISS 检索 Top-4 原文片段，同时在三元组里匹配
问题提及人物的相关关系（字面匹配不到时用 **LLM 人物链接**兜底，如问题写
「孙悟空」而图谱规范名是「孙大圣」），两者拼进 prompt 交给 LLM
（`temperature=0.3, max_tokens=800`），要求注明依据片段编号、资料不足时直言不知道。

首次问答会对全部约 1260 个 chunk 调 API 嵌入（每请求 20 条，约 1 分钟），
结果缓存到 `output/xiyouji_vectors.npz`，之后走缓存秒开。查询向量与文档向量
同用一个 embedder（`ApiEmbedder`），保证同源可比。

### 4.3 日志

所有命令的日志**同时输出到控制台和文件**，格式 `HH:MM:SS 消息`：

- `build` → `output/build.log`
- `ask` / `chat` → `output/qa.log`

日志每次运行覆盖重写。`build` 每完成一个 chunk 打一行（人物、关系数、进度%、
平均速度、耗时、ETA、累计人物/三元组），长时间无 chunk 完成时每 30s 打一行
`[心跳]` 进度。semantica 自带的 🔄/✅ 进度条已通过 `SEMANTICA_DISABLE_PROGRESS=1`
关闭（刷屏且打断日志行）。

---

## 5. `ontology_demo.py`：本体推理演示（无需 API Key，离线可跑）

用 `data/v26.10.19/` 快照 + semantica 的产生式规则系统（`reasoning` 模块），
讲清 ontology 与 KG / GraphRAG 的差异——**KG 存事实，GraphRAG 给答案，
Ontology 懂规则：能推导、能证明、可驱动动作**。

```bash
uv run ontology_demo.py [--artifacts data/v26.10.19] [--rules rules/西游记.rules]
uv run ontology_demo.py -i                             # 交互模式，逐步讲解
```

规则库（TBox）独立存放在 **`rules/西游记.rules`**：纯文本 DSL（`IF...AND...THEN`
与 semantica 原生语法一致，`RULE`/`ACTION` 指令挂动作，`#` 注释），**规则是数据
不是代码**——编辑文件重跑即生效，也可用 `--rules` 换一套规则演示其他领域；
`ACTION call` 引用的动作函数在脚本的 `ACTION_FUNCS` 注册表里扩展。

交互模式（`-i`）在每个演示步骤后暂停，方便分享时一步一步解释；暂停期间可
**现场响应观众提问**：

| 命令 | 作用 |
|---|---|
| 回车 | 继续下一步 |
| `f [关键词]` | 查工作记忆中的事实（如 `f 牛魔王`） |
| `r` | 查看当前规则库（TBox） |
| `why 目标` | 反向链现场证明（如 `why 护僧义务(孙悟空)` → 规则+前提） |
| `h` / `q` | 帮助 / 退出 |

演示内容（纯符号计算，全程 < 1s）：

| 步骤 | 内容 | 关注点 |
|---|---|---|
| 事实基座 ABox | 加载 597 条三元组 + 人工断言 2 条原文补充事实（结义/父子） | 实例层；手工断言是本体系统的正规操作 |
| 规则库 TBox | 从 `rules/西游记.rules` 加载 5 条规则：法脉传递、世侄/世伯、护僧义务、营救（带动作） | GraphRAG 没有的概念层；规则是数据，编辑文件重跑即生效 |
| 事件注入 + 反向链 | **现场喊一句口语事件**（如「师父被白骨精抓走了」，交互模式输入；非交互自动模拟）→ 最小解析形式化为「抓走(白骨精, 唐僧)」注入 → 目标驱动证明「应营救(孙悟空, 白骨精)」 | 图谱之外的事实来源；感知/NLU→形式化；可证明性 + 证明链 |
| 前向链推理 | 数据驱动推至不动点：派生 69 条图谱里没有的新事实（0.25s） | 隐性关系推导（世侄(孙悟空,红孩儿) 等） |
| 动作执行 | `AssertAction` 写回图谱、`CallAction` 生成营救任务卡**并推送飞书群告警**、`EmitEventAction` 推送事件 | 推理的输出不止文本，能触达真实 IM 群 |
| 一致性噪声 | 6 条自环 +「全真」等噪声实体如实获得义务 | 垃圾进垃圾出→需要公理约束与数据治理 |

产物：`output/ontology_demo_derived.json`（派生事实+证明链）、`rescue_missions.md`
（营救任务卡）、`ontology_demo_kg.json` / `ontology_demo_kg.html`（写回推理边后的图谱）。

飞书告警为可选增强：`.env` 配置 `FEISHU_HOOK_URL`（群机器人 webhook）后，营救规则
命中时推送群告警；`FEISHU_NOTIFY`（默认 `孙悟空`）为通知名单——任务卡对所有命中者
都写，群告警只发名单内的人（推理层一视同仁，通知策略层可配置）。未配置 webhook
则静默跳过，其余演示不受影响、保持离线可跑。

## 6. 依赖裁剪（为什么不用 `semantica[all]`）

`semantica[all]` 会合并 40+ 个 extras，其中几个重型 haul：

| extra | 拉进来的包 | 实测体积 | 本项目是否用到 |
|---|---|---|---|
| `models-huggingface` | `torch` + 13 个 `nvidia-*-cu12` + `triton` + `transformers` | ~7.0G | 否 |
| `embeddings-local` | `sentence-transformers`（→ torch）、`onnxruntime`、`tokenizers` | 连带 torch | 否，嵌入走 API |
| `parse-docling` | `docling`、`docling-ibm-models`（→ torch/torchvision） | 连带 torch | 否 |
| `media` | `opencv-python`、`librosa` | ~200M | 否 |
| `viz` | `matplotlib`、`seaborn`、`plotly`、`d3blocks`、`umap-learn`、`ipywidgets` | ~700M | 只需 `plotly` |
| `nlp-spacy` | `spacy` + 模型 | ~500M | 否，抽取全走 LLM |
| `parse-pdf` | `pdfminer.six` 等 | 小 | 否，语料只有 txt |
| `cloud` / `infra` / `graph-all` / `vectorstore-all` 等 | boto3、celery、neo4j、pymilvus、pinecone… | 若干 | 否 |

semantica 对这些能力均为**惰性导入**（`safe_import` / try-except），缺包不影响
本项目链路。因此 `pyproject.toml` 只声明实际用到的部分：

```toml
dependencies = [
    "semantica[llm-openai,vectorstore-faiss]>=0.7.0",
    "plotly>=6.0",           # KGVisualizer 可视化实际只依赖 plotly
    "python-dotenv>=1.2.1",
]
```

裁剪后 `.venv` 实测 **678M**（装 `[all]` 约 7.6G，省下的主要是 `nvidia` 3.2G +
`torch` 1.2G + `triton` 0.9G + spaCy/fastembed 系列）。若哪天要用被裁掉的能力，
按官方 extras 补装即可：`pip install "semantica[nlp-spacy]"` 等。

## 7. 已知问题与注意事项

1. **思考模式默认关闭**：Qwen 思考模式开启时实测 37~54s/chunk（reasoning token 占输出 70~95%），关闭后 2~4s/chunk。semantica 的 `OpenAIProvider` 只透传 temperature/max_tokens 等白名单参数、传不进 `extra_body`，脚本在 openai SDK 层给 `chat.completions.create` 注入 `enable_thinking=False`（`ENABLE_THINKING=1` 可恢复开启）。失败 chunk 会打印原因并跳过，不中断整轮。
2. **semantica 本地嵌入在本机会静默降级成 hash 伪向量**（两个坑叠加）：
   - `EmbeddingGenerator(method=..., model_name=...)` 的顶层 kwargs **不生效**，模型配置必须写成 `EmbeddingGenerator(text={"method": ..., "model_name": ...})`，否则落到默认英文模型 `bge-small-en-v1.5`；
   - `VectorStore(embedding_generator=...)` 入参**被忽略**，内部固定自建默认 `EmbeddingGenerator()`，`search()` 用的就是它——需构造后手动 `store.embedder = 自己的生成器`；
   - 本机 HuggingFace（含 hf-mirror）不可达，模型下载失败后 fastembed **不报错而是降级为 hash 向量**，检索退化成字面匹配且难以察觉。脚本已设置 `HF_HUB_OFFLINE=1` 让它快速失败，并用 `ApiEmbedder`（OpenAI 兼容 `/embeddings` 接口，429 限流自动退避重试）取代本地嵌入。运行时若看到一行 `fastembed not available ... Using fallback embedding method`，来自 VectorStore 内部自建的默认 embedder，已被 `store.embedder = ApiEmbedder(...)` 替换，属无害噪音。鉴别是否踩坑看**向量维度**：`bge-small-en-v1.5`=384 维、`zh-v1.5`=512 维，维度与标称模型对不上即已降级（加载失败的兜底维度恰是 384）。
3. **别名归并质量取决于模型**：`merge_aliases` 每批一次 LLM 调用（`temperature=0`，`generate_structured` 强制 JSON），只接受「别名和规范名都在抽取结果里」的映射，LLM 幻觉出的名字会被丢弃；整批失败自动降级为不归并。规范名取自抽取结果本身：采样少时可能是「孙大圣」「斗战胜佛」而非「孙悟空」（放大 `--chunks` 后常用名会进入列表并成为规范名）。关闭思考模式后归并更激进，prompt 已加「不同人物绝不能合并」的硬约束兜底。
4. `semantica.log` 中的 Neo4j 报错来自 `graph_store` 连通性自检，本地没起 Neo4j 不影响主流程。
5. **历史踩坑备忘**（相关依赖已裁掉，重新引入时注意）：
   - 中文不要用 `method="pattern"` 抽实体：英文规则（大写词、日期/金额正则），中文前 3000 字实测 0 实体；
   - 0.7.0 的 `PDFParser.extract_text` 把 `pages=None` 传进 `options.get` 导致默认值失效，报 `'NoneType' object is not iterable`，需显式传 `pages=range(1000)`；
   - `LanguageDetector` 依赖 `langdetect`，缺包时不报错、语言检测恒返回 `en`。
6. **`GraphBuilder(merge_entities=True)` 会模糊合并实体**：内部走 `EntityResolver` 相似度归并，实测把「孙行者/行者」乃至多个「南无X佛」并成同一节点（28 人/180 组三元组 → 10 节点/7 边），图谱指标严重失真。本项目去重与别名归一已由上游 LLM 完成，用 `merge_entities=False`，节点/边与抽取结果一一对应（37 人/342 组 → 37 节点/338 边，差值为归并自环）。

## 8. 后续可做

- 谓词语义合并（打败 / 收服 / 降伏），进一步压缩三元组
- 把 `GraphAnalyzer` 的派系/核心人物排行注入问答 prompt，作为结构化上下文
- 增量构建：按 chunk 缓存 LLM 抽取结果，重跑只补新 chunk
- ontology 演示进阶：`OWLGenerator` 导出 .owl（可进 Protégé）、`OxigraphStore` +
  SPARQL 精确查询、`LLMOntologyGenerator` 从三元组自动归纳类层次 +
  `CompetencyQuestionsManager` 能力问题、`TemporalReasoning` 关系演变（结义→反目）
