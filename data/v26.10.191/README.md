# v26.10.19 产物快照

2026-10-29 由 `xiyouji.py build --chunks 100 --workers 6` 从 `data/西游记.txt` 生成（耗时 182s）。
模型：抽取/问答 `qwen3.8-flash`（思考模式关），嵌入 `qwen3.7-text-embedding-flash`（1024 维）。

规模：**392 人物 / 597 组三元组**；别名归并 86 组（三藏/唐三藏/唐长老/取经人→唐僧 等）；
最大连通分量 274 节点，119 个社区（modularity 0.657），核心人物：孙悟空、唐僧、猪悟能、沙和尚。

| 文件 | 用途 |
|---|---|
| `xiyouji_triples.json` | 三元组（问答的图谱上下文） |
| `xiyouji_vectors.npz` + `xiyouji_chunks.json` | 全文向量索引缓存（1260 chunk × 1024 维），推理免重新嵌入 |
| `xiyouji_kg.json` | semantica 图谱导出 |
| `xiyouji_kg.html` | 交互式可视化网络图（浏览器直接打开） |
| `xiyouji_analysis.json` | GraphAnalyzer 分析结果（指标/中心性/社区） |

## 用法（无需 build，直接从本快照推理/呈现）

```bash
uv run xiyouji.py ask --artifacts data/v26.10.19 "孙悟空的师父是谁？"
uv run xiyouji.py chat --artifacts data/v26.10.19     # 交互式问答
uv run ontology_demo.py --artifacts data/v26.10.19    # 本体推理演示（无需 API，规则→推理→动作）
```

呈现：浏览器打开 `xiyouji_kg.html`；统计结论见 `xiyouji_analysis.json`。
