"""《西游记》人物关系抽取 + 简单问答（基于 semantica）

全链路覆盖 semantica 的 ingest / parse / normalize / split / semantic_extract /
kg / vector_store / export / visualization / llms 模块。
所有语义判断（实体识别、关系抽取、别名归并、问答生成）均由 LLM 完成，
不使用 pattern / spaCy 等规则类抽取；向量化走 OpenAI 兼容 API embedding
（默认 qwen3.7-text-embedding-flash，.env 的 EMBED_MODEL 可覆盖）。

LLM 配置读取 .env：
    MODEL_PROVIDER / MODEL_NAME / BASE_URL / API_KEY

用法：
    uv run xiyouji.py build [--chunks 100] [--workers 6] [--all] [--no-alias]
        从西游记全文均匀采样 chunk，用 LLM 抽取人物(PERSON)和人物关系，
        再用 LLM 归并人物别名（悟空/孙行者/齐天大圣 → 孙悟空），
        构建知识图谱、做图谱分析并导出
        （output/xiyouji_kg.json、xiyouji_kg.html、xiyouji_triples.json、
          xiyouji_analysis.json）

    uv run xiyouji.py ask "孙悟空的师父是谁？"
        问答：向量检索原文片段 + 图谱人物关系 作为上下文，交给 LLM 生成答案
        加 --artifacts data/v26.10.19 可直接用产物快照推理，无需先 build

    uv run xiyouji.py chat [--artifacts DIR]
        交互式问答循环（输入 q 退出）
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

# HuggingFace 在本机不可达：关掉在线模型检查/下载。否则 semantica 内部
# 自建的本地嵌入组件会先花几分钟走下载重试，再静默降级成 hash 伪向量
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# 关闭 semantica 自带进度条（🔄/✅ 刷屏且打断日志行，进度由本脚本自己打）
os.environ.setdefault("SEMANTICA_DISABLE_PROGRESS", "1")

import numpy as np
from dotenv import dotenv_values
from openai import OpenAI as OpenAIClient

from semantica.ingest import FileIngestor
from semantica.parse import DocumentParser
from semantica.normalize import TextCleaner
from semantica.split import TextSplitter
from semantica.semantic_extract import NERExtractor, RelationExtractor
from semantica.kg import GraphBuilder, GraphAnalyzer
from semantica.vector_store import VectorStore
from semantica.export import JSONExporter
from semantica.visualization import KGVisualizer
from semantica.llms import OpenAI as SemanticaLLM

# ----------------------------------------------------------------- 配置
ENV = dotenv_values(".env")
MODEL_NAME = ENV.get("MODEL_NAME", "")
BASE_URL = ENV.get("BASE_URL", "")
API_KEY = ENV.get("API_KEY", "")
PROVIDER = ENV.get("MODEL_PROVIDER", "openai")
ENABLE_THINKING = ENV.get("ENABLE_THINKING", "0") == "1"   # Qwen 思考模式

if not ENABLE_THINKING:
    # 关闭 Qwen 思考模式：推理时延和 token 消耗都能降一个量级。
    # semantica 的 OpenAIProvider 只透传 temperature/max_tokens 等白名单
    # 参数，extra_body 传不进去，只能在 openai SDK 层给
    # chat.completions.create 注入 enable_thinking=False；
    # 对本进程全部 chat 调用生效（NER/RE 抽取、别名归并、人物链接、问答）
    from openai.resources.chat.completions import Completions as _Completions

    _orig_create = _Completions.create

    def _create_no_thinking(self, *args, **kwargs):
        extra = dict(kwargs.get("extra_body") or {})
        extra.setdefault("enable_thinking", False)
        kwargs["extra_body"] = extra
        return _orig_create(self, *args, **kwargs)

    _Completions.create = _create_no_thinking

TXT_PATH = "data/西游记.txt"
OUT_DIR = Path("output")

CHUNK_SIZE = 600       # LLM 抽取与向量检索单元
CHUNK_OVERLAP = 50
EMBED_MODEL = ENV.get("EMBED_MODEL", "qwen3.7-text-embedding-flash")
EMBED_BATCH = 20       # embedding API 单次请求的文本条数（服务端上限 20）

TRIPLE_FILE = OUT_DIR / "xiyouji_triples.json"
KG_FILE = OUT_DIR / "xiyouji_kg.json"
KG_HTML = OUT_DIR / "xiyouji_kg.html"
ANALYSIS_FILE = OUT_DIR / "xiyouji_analysis.json"
VECTOR_FILE = OUT_DIR / "xiyouji_vectors.npz"
CHUNK_FILE = OUT_DIR / "xiyouji_chunks.json"

ALIAS_BATCH = 200      # 别名归并时每次交给 LLM 的人名数


def use_artifacts_dir(d: str) -> None:
    """把产物路径整体切到目录 d（如快照 data/v26.10.19），
    让 ask/chat 直接用固化的图谱与向量索引推理，无需重新 build"""
    global TRIPLE_FILE, KG_FILE, KG_HTML, ANALYSIS_FILE, VECTOR_FILE, CHUNK_FILE
    p = Path(d)
    TRIPLE_FILE = p / TRIPLE_FILE.name
    KG_FILE = p / KG_FILE.name
    KG_HTML = p / KG_HTML.name
    ANALYSIS_FILE = p / ANALYSIS_FILE.name
    VECTOR_FILE = p / VECTOR_FILE.name
    CHUNK_FILE = p / CHUNK_FILE.name

# 限定要抽取的人物关系类型，控制 LLM 输出范围
RELATION_TYPES = [
    "师徒", "父子", "母子", "父女", "母女", "夫妻", "兄弟", "姐妹",
    "结义", "朋友", "敌人", "主仆", "同门", "亲属", "转世", "化身",
    "杀死", "打败", "收服", "抓走", "救出", "帮助", "求助", "欺骗",
    "指使", "报复", "爱慕", "挑拨", "认亲", "上下级", "师兄弟",
]

TOP_K_CHUNKS = 4       # 问答时检索的原文片段数


# ----------------------------------------------------------- 日志
def setup_logging(name: str) -> logging.Logger:
    """实时日志：控制台 + 日志文件，两者都不缓冲，
    可另开终端 tail -f output/<name>.log 观察进度"""
    OUT_DIR.mkdir(exist_ok=True)
    logger = logging.getLogger(f"xiyouji.{name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(OUT_DIR / f"{name}.log", mode="w",
                             encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)

    logger.info("=== %s 开始 (%s) ===", name, datetime.now().strftime("%F %T"))
    return logger


# ----------------------------------------------------------- 通用工具
def llm_kwargs() -> dict:
    return dict(
        provider=PROVIDER,
        llm_model=MODEL_NAME,
        api_key=API_KEY,
        base_url=BASE_URL,
    )


def make_ner() -> NERExtractor:
    return NERExtractor(method="llm", entity_types=["PERSON"], **llm_kwargs())


def make_re() -> RelationExtractor:
    return RelationExtractor(
        method="llm",
        relation_types=RELATION_TYPES,
        min_confidence=0.0,
        **llm_kwargs(),
    )


def make_llm() -> SemanticaLLM:
    return SemanticaLLM(model=MODEL_NAME, api_key=API_KEY, base_url=BASE_URL)


class ApiEmbedder:
    """OpenAI 兼容接口的 embedding 客户端（DashScope qwen3.7-text-embedding-flash）

    semantica 的 EmbeddingGenerator 只支持本地 fastembed / sentence_transformers，
    而本机访问不了 HuggingFace，本地模型会静默降级成 hash 伪向量（检索退化为
    字面匹配）。因此 embedding 改走 API；本类接口对齐 EmbeddingGenerator 的
    generate_embeddings，可直接赋给 VectorStore.embedder，保证查询向量与
    文档向量同源。
    """

    RETRY_WAITS = (20, 40, 60, 60, 60)   # 429 限流时的退避重试间隔（秒）

    def __init__(self, model: str = EMBED_MODEL, batch: int = EMBED_BATCH,
                 log: logging.Logger | None = None):
        self.client = OpenAIClient(api_key=API_KEY, base_url=BASE_URL)
        self.model = model
        self.batch = batch
        self.log = log

    def _create(self, batch: list[str]):
        """单批请求；429（每分钟 token 限流）自动退避重试"""
        for wi, wait in enumerate((0, *self.RETRY_WAITS)):
            if wait:
                if self.log:
                    self.log.info("    >> embedding 被限流(429)，%ds 后重试 ...",
                                  wait)
                time.sleep(wait)
            try:
                return self.client.embeddings.create(model=self.model,
                                                     input=batch)
            except Exception as exc:
                if (getattr(exc, "status_code", None) != 429
                        or wi == len(self.RETRY_WAITS)):
                    raise

    def generate_embeddings(self, texts):
        """str → 单条向量 np.ndarray；list[str] → 向量列表"""
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        out: list = []
        for i in range(0, len(items), self.batch):
            resp = self._create(items[i:i + self.batch])
            out.extend(d.embedding
                       for d in sorted(resp.data, key=lambda d: d.index))
        vecs = [np.asarray(v, dtype="float32") for v in out]
        return vecs[0] if single else vecs


def split_text(text: str) -> list[str]:
    cleaner = TextCleaner()
    splitter = TextSplitter(
        method="recursive",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；"],
    )
    return [c.text for c in splitter.split(cleaner.clean(text))]


def load_corpus() -> str:
    src = FileIngestor().ingest(TXT_PATH)
    return DocumentParser().extract_text(src[0].path)


def sample_indices(total: int, n: int) -> list[int]:
    """在全文范围内均匀取 n 个 chunk 下标（覆盖全书 100 回）"""
    if n >= total:
        return list(range(total))
    return sorted(set(np.linspace(0, total - 1, n).astype(int).tolist()))


def fmt_dur(sec: float) -> str:
    """秒数 -> '45s' / '8m12s' / '1h02m'"""
    sec = int(max(sec, 0))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m{sec % 60:02d}s"
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m"


# ----------------------------------------------------------- 抽取单个 chunk
def process_chunk(idx: int, text: str,
                  log: logging.Logger) -> tuple[int, list, list]:
    """返回 (chunk下标, 人物实体文本列表, [(subj, pred, obj), ...])"""
    try:
        ner, re = make_ner(), make_re()
        ents = [
            e for e in ner.extract(text)
            if e.label == "PERSON" and 2 <= len(e.text.strip()) <= 6
        ]
        names = sorted({e.text.strip() for e in ents})
        if not ents:
            return idx, [], []
        rels = re.extract(text, entities=ents)
        triples = [
            (r.subject.text.strip(), r.predicate, r.object.text.strip())
            for r in rels
            if r.subject.label == "PERSON" and r.object.label == "PERSON"
            and r.subject.text.strip() and r.object.text.strip()
        ]
        return idx, names, triples
    except Exception as exc:
        log.warning("    [chunk %d] 失败: %s", idx, exc)
        return idx, [], []


# ------------------------------------------------- LLM 别名归并（实体对齐）
def merge_aliases(names: list[str], log: logging.Logger) -> dict[str, str]:
    """用 LLM 把同一人物的不同称呼归并到规范名，返回 {别名: 规范名}。

    「悟空 / 孙行者 / 齐天大圣 / 猴王 都是孙悟空」这类判断是语义问题，
    规则写不全，交给 LLM；任何一批失败都只跳过该批，不影响主流程。
    """
    if len(names) < 2:
        return {}
    valid = set(names)
    llm = make_llm()
    batches = [names[i:i + ALIAS_BATCH]
               for i in range(0, len(names), ALIAS_BATCH)]
    mapping: dict[str, str] = {}
    for bi, batch in enumerate(batches, 1):
        prompt = (
            "下面是从《西游记》全文抽取的人物名列表，其中可能有同一人物的不同称呼"
            "（别名、字号、诨名、封号等）。\n"
            "例：悟空、孙行者、齐天大圣、猴王、行者、老孙 都指孙悟空；"
            "八戒、猪悟能、悟能 都指猪八戒。\n"
            "请找出指代同一人物的名字，输出 JSON 对象：key 是别名，value 是该人物"
            "最完整、最常用的规范名。规范名必须也在列表中；若列表中没有最全形式，"
            "选其中较完整的一个作规范名（如「孙行者」优于「行者」）。\n"
            "严格要求：\n"
            "- 只合并同一人物的不同称呼；不同人物绝不能合并"
            "（如 猪八戒 和 沙和尚 是两个人，不可合并；唐僧 和 孙悟空 是师徒，"
            "也不可合并）。\n"
            "- 没有把握就不要合并，宁缺毋滥；规范名自身不要作为 key。\n"
            "只输出 JSON。\n\n"
            "人物名列表：\n" + json.dumps(batch, ensure_ascii=False)
        )
        try:
            result = llm.generate_structured(prompt, temperature=0.0)
        except Exception as exc:
            log.warning("    别名归并第 %d/%d 批失败，跳过: %s",
                        bi, len(batches), exc)
            continue
        if not isinstance(result, dict):
            log.warning("    别名归并第 %d/%d 批返回格式异常，跳过", bi,
                        len(batches))
            continue
        for alias, canon in result.items():
            if (isinstance(alias, str) and isinstance(canon, str)
                    and alias in valid and canon in valid and alias != canon):
                mapping[alias] = canon
        log.info("    别名归并第 %d/%d 批完成，累计 %d 组", bi, len(batches),
                 len(mapping))
    return mapping


def canonical(name: str, mapping: dict[str, str]) -> str:
    """沿 mapping 追溯到规范名（带环保护）"""
    seen = set()
    while name in mapping and name not in seen:
        seen.add(name)
        name = mapping[name]
    return name


def apply_aliases(agg: dict[tuple, dict], name_count: dict[str, int],
                  mapping: dict[str, str]) -> tuple[dict, dict]:
    """把别名映射应用到三元组聚合表和人名计数上，并重新聚合"""
    counts: dict[str, int] = {}
    for n, c in name_count.items():
        k = canonical(n, mapping)
        counts[k] = counts.get(k, 0) + c
    new_agg: dict[tuple, dict] = {}
    for (s, p, o), v in agg.items():
        s2, o2 = canonical(s, mapping), canonical(o, mapping)
        if s2 == o2:
            continue                      # 归并后自环没有意义，丢弃
        e = new_agg.setdefault((s2, p, o2), {"count": 0, "chunks": []})
        e["count"] += v["count"]
        for ci in v["chunks"]:
            if ci not in e["chunks"] and len(e["chunks"]) < 3:
                e["chunks"].append(ci)
    return new_agg, counts


# ----------------------------------------------------------- 图谱分析
def log_graph_analysis(analysis: dict, log: logging.Logger) -> None:
    """输出 GraphAnalyzer 关键结果：指标 / 连通性 / 社区(派系) / 核心人物"""
    metrics = analysis.get("metrics", {})
    for k in ("num_nodes", "num_edges", "density", "avg_degree", "max_degree"):
        if k in metrics:
            log.info("    %s: %s", k, metrics[k])
    conn = analysis.get("connectivity", {})
    if "num_components" in conn:
        log.info("    连通分量: %d 个，最大分量 %s 个节点",
                 conn["num_components"], conn.get("largest_component_size"))
    comm = analysis.get("communities", {})
    comms = comm.get("communities") or []
    if comms:
        log.info("    社区发现（人物派系）: %d 个社区，modularity=%.3f",
                 len(comms), comm.get("modularity") or 0)
    degree = (analysis.get("centrality", {})
              .get("centrality_measures", {}).get("degree", {}))
    rankings = degree.get("rankings") or []
    if rankings:                                  # [{node, score}, ...]
        top = [(r["node"], r["score"]) for r in rankings[:8]]
    else:                                         # {node: score}
        top = sorted(degree.get("centrality", {}).items(),
                     key=lambda kv: kv[1], reverse=True)[:8]
    if top:
        log.info("    核心人物（度中心性 TOP8）: %s",
                 "、".join(f"{n}({s:g})" for n, s in top))


# ----------------------------------------------------------- build
def build(args) -> None:
    log = setup_logging("build")
    t0 = time.time()
    log.info("[1/5] 解析《西游记》全文 ...")
    text = load_corpus()
    all_texts = split_text(text)
    log.info("    %d 字符 -> %d 个 chunk (%.1fs)",
             len(text), len(all_texts), time.time() - t0)

    indices = sample_indices(len(all_texts),
                             len(all_texts) if args.all else args.chunks)
    log.info("[2/5] LLM 抽取人物关系：采样 %d 个 chunk，model=%s，workers=%d，"
             "思考模式=%s", len(indices), MODEL_NAME, args.workers,
             "开" if ENABLE_THINKING else "关")

    agg: dict[tuple, dict] = {}          # (s,p,o) -> {count, chunks}
    name_count: dict[str, int] = {}
    done = 0
    t1 = time.time()
    total = len(indices)

    def stat_line() -> str:
        """进度摘要：完成数/百分比/平均速度/耗时/ETA/累计产出"""
        el = time.time() - t1
        if done:
            speed = f"{el / done:.0f}s/chunk"
            eta = f"剩余 ~{fmt_dur(el / done * (total - done))}"
        else:
            speed, eta = "-", "剩余 计算中"
        return (f"{done}/{total} ({100 * done / total:.0f}%) | {speed} | "
                f"耗时 {fmt_dur(el)}, {eta} | 人物 {len(name_count)} / "
                f"三元组 {len(agg)} 组")

    # 心跳线程：LLM 调用间隔较久时，每 30s 也打一行进度，避免“像卡住了”
    stop_hb = threading.Event()

    def heartbeat() -> None:
        while not stop_hb.wait(30):
            log.info("    >> [心跳] %s", stat_line())

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_chunk, i, all_texts[i], log): i
                       for i in indices}
            for fut in as_completed(futures):
                idx, names, triples = fut.result()
                for n in names:
                    name_count[n] = name_count.get(n, 0) + 1
                for s, p, o in triples:
                    key = (s, p, o)
                    if key not in agg:
                        agg[key] = {"count": 0, "chunks": []}
                    agg[key]["count"] += 1
                    if len(agg[key]["chunks"]) < 3:
                        agg[key]["chunks"].append(idx)
                done += 1
                log.info("    chunk#%-4d 人物 %s, 关系 %d 条 | %s",
                         idx, "、".join(names[:6]) or "-", len(triples),
                         stat_line())
    finally:
        stop_hb.set()

    if args.no_alias:
        log.info("[3/5] LLM 别名归并：已跳过 (--no-alias)")
    elif name_count:
        log.info("[3/5] LLM 别名归并：%d 个人物名待归一 ...", len(name_count))
        mapping = merge_aliases(sorted(name_count), log)
        if mapping:
            sample = "、".join(f"{a}→{c}"
                              for a, c in list(mapping.items())[:8])
            log.info("    归并 %d 个别名: %s%s", len(mapping), sample,
                     " ..." if len(mapping) > 8 else "")
            agg, name_count = apply_aliases(agg, name_count, mapping)
        else:
            log.info("    未发现可归并的别名")
    else:
        log.info("[3/5] LLM 别名归并：无人物，跳过")

    triples = sorted(
        (
            {"subject": s, "predicate": p, "object": o,
             "count": v["count"], "chunks": v["chunks"]}
            for (s, p, o), v in agg.items()
        ),
        key=lambda t: -t["count"],
    )
    TRIPLE_FILE.write_text(
        json.dumps(triples, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log.info("[4/5] 图谱构建：%d 组三元组已保存 %s", len(triples), TRIPLE_FILE)

    from semantica.semantic_extract.types import Entity, Relation

    def person(name: str) -> Entity:
        return Entity(text=name, label="PERSON", start_char=0,
                      end_char=len(name), confidence=1.0)

    # 实体表 = NER 人名 ∪ 三元组端点（防关系里出现 NER 列表之外的名字）
    all_names = (set(name_count) | {t["subject"] for t in triples}
                 | {t["object"] for t in triples})
    entities = [person(n) for n in sorted(all_names)]
    relationships = [
        Relation(subject=person(t["subject"]), predicate=t["predicate"],
                 object=person(t["object"]), confidence=t["count"])
        for t in triples
    ]
    # merge_entities=False：框架自带的模糊合并会把相近但不同的人物误并
    # （实测把多个「南无X佛」并成一个节点），去重/别名归一已由上游 LLM 完成，
    # 关闭后节点/边忠实对应抽取结果
    graph = GraphBuilder(merge_entities=False).build(
        {"entities": entities, "relationships": relationships}
    )
    JSONExporter().export_knowledge_graph(graph, KG_FILE)
    try:
        KGVisualizer().visualize_network(graph, output="interactive",
                                         file_path=KG_HTML)
    except Exception as exc:
        log.warning("    可视化跳过: %s", exc)

    analysis = GraphAnalyzer().analyze(graph)
    ANALYSIS_FILE.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8",
    )
    log.info("    图谱分析 (GraphAnalyzer) 结果已保存 %s", ANALYSIS_FILE)
    log_graph_analysis(analysis, log)

    log.info("[5/5] 结果统计")
    chars = sorted(name_count.items(), key=lambda kv: kv[1], reverse=True)
    log.info("    识别人物 %d 个，关系三元组 %d 组", len(name_count), len(triples))
    log.info("    出现最多的人物: %s",
             "、".join(f"{n}({c})" for n, c in chars[:12]))
    log.info("    高频人物关系 TOP 15:")
    for t in triples[:15]:
        log.info("      %s --%s--> %s (出现 %d 次)", t["subject"],
                 t["predicate"], t["object"], t["count"])
    log.info("产物: %s / %s / %s / %s", KG_FILE, KG_HTML, TRIPLE_FILE,
             ANALYSIS_FILE)
    log.info("=== build 完成，总耗时 %.0fs ===", time.time() - t0)


# ----------------------------------------------------------- 问答
def ensure_retrieval(logger: logging.Logger | None = None
                     ) -> tuple[VectorStore, list[str]]:
    """向量检索索引（首次调用时走 API 嵌入对全文建立，之后用本地缓存）"""
    log = logger or setup_logging("qa")
    embedder = ApiEmbedder(log=log)
    if VECTOR_FILE.exists() and CHUNK_FILE.exists():
        data = np.load(VECTOR_FILE)
        texts = json.loads(CHUNK_FILE.read_text(encoding="utf-8"))
        vectors = data["vectors"]
        log.info("[索引] 命中缓存：%d 个 chunk × %d 维", len(texts),
                 vectors.shape[1])
    else:
        log.info("[索引] 首次问答，正在对全文建立向量索引（model=%s）...",
                 EMBED_MODEL)
        t0 = time.time()
        text = load_corpus()
        texts = split_text(text)
        log.info("[索引] %d 字符 -> %d 个 chunk，开始嵌入（批量 %d/请求）...",
                 len(text), len(texts), EMBED_BATCH)
        parts, step = [], 200
        for i in range(0, len(texts), step):
            parts.extend(embedder.generate_embeddings(texts[i:i + step]))
            log.info("    >> 嵌入 %d/%d (%.0f%%)，耗时 %.0fs",
                     min(i + step, len(texts)), len(texts),
                     100 * min(i + step, len(texts)) / len(texts),
                     time.time() - t0)
        vectors = np.asarray(parts, dtype="float32")
        np.savez(VECTOR_FILE, vectors=vectors)
        CHUNK_FILE.write_text(json.dumps(texts, ensure_ascii=False),
                              encoding="utf-8")
        log.info("[索引] 完成：%d 个 chunk × %d 维已缓存，耗时 %.0fs",
                 len(texts), vectors.shape[1], time.time() - t0)

    store = VectorStore(backend="faiss", dimension=vectors.shape[1])
    # 注意：VectorStore 会忽略 embedding_generator 入参、内部自建默认英文
    # 本地模型（离线时静默降级为 hash 伪向量），必须显式替换 embedder，
    # 否则 search() 的查询向量与文档向量不同源
    store.embedder = embedder
    store.store(vectors, documents=texts,
                metadata=[{"chunk_id": i} for i in range(len(texts))])
    return store, texts


def load_triples() -> list[dict]:
    if not TRIPLE_FILE.exists():
        sys.exit("未找到关系数据，请先运行: uv run xiyouji.py build")
    return json.loads(TRIPLE_FILE.read_text(encoding="utf-8"))


def link_persons(question: str, names: list[str],
                 log: logging.Logger) -> list[str]:
    """字面匹配不到时，用 LLM 把问题里的人物链接到图谱中的人名。

    图谱规范名可能是「孙大圣」而问题写「孙悟空」——称呼对齐是语义判断，
    交给 LLM；失败时返回空列表，问答退化为纯向量检索，不中断。
    """
    prompt = (
        f"问题：{question}\n\n"
        "知识图谱中的人物名列表：\n" + json.dumps(names, ensure_ascii=False) +
        "\n\n问题中提到的人物，在列表里可能用的是别的称呼"
        "（如问题说「孙悟空」，列表里是「孙大圣」，应视为同一人物）。\n"
        "请选出问题所指的人物对应的列表内人名，输出 JSON 数组（最多 3 个）；"
        "没有则输出 []。只输出 JSON。"
    )
    try:
        result = make_llm().generate_structured(prompt, temperature=0.0)
    except Exception as exc:
        log.warning("[问答] LLM 人物链接失败，跳过图谱上下文: %s", exc)
        return []
    if not isinstance(result, list):
        return []
    valid = set(names)
    linked = [n for n in result if isinstance(n, str) and n in valid]
    if linked:
        log.info("[问答] LLM 人物链接: %s", "、".join(linked))
    return linked[:3]


def graph_context(question: str, triples: list[dict],
                  log: logging.Logger) -> str:
    """找出问题中提到的人物，取其相关关系作为上下文"""
    names = sorted({t[k] for t in triples for k in ("subject", "object")},
                   key=len, reverse=True)
    mentioned = [n for n in names if n in question]
    if not mentioned:
        mentioned = link_persons(question, names, log)
    if not mentioned:
        return ""
    lines = []
    for n in mentioned[:3]:
        rels = [t for t in triples
                if t["subject"] == n or t["object"] == n][:10]
        for t in rels:
            lines.append(f"{t['subject']} --{t['predicate']}--> {t['object']}"
                         f"（原文出现 {t['count']} 次）")
    return "已知人物关系（知识图谱）:\n" + "\n".join(lines[:20])


def ask(question: str, logger: logging.Logger | None = None) -> str:
    log = logger or setup_logging("qa")
    store, texts = ensure_retrieval(log)
    triples = load_triples()

    log.info("[问答] 问题: %s", question)
    hits = store.search(question, limit=TOP_K_CHUNKS)
    log.info("[问答] 向量检索命中 %d 个片段: %s", len(hits),
             [round(h["score"], 3) for h in hits])
    passages = "\n\n".join(
        f"【片段{i + 1}】" + (h.get("metadata") or {}).get("document", "")[:600]
        for i, h in enumerate(hits)
    )
    gctx = graph_context(question, triples, log)
    log.info("[问答] 图谱上下文 %d 字，原文上下文 %d 字", len(gctx), len(passages))

    prompt = (
        "你是《西游记》阅读助手。请仅依据下面给出的原文片段和人物关系回答问题，"
        "回答要简洁，并在末尾注明依据的片段编号。如果资料不足以回答，请直说不知道。\n\n"
        f"问题：{question}\n\n{gctx}\n\n原文片段：\n{passages}"
    )
    log.info("[问答] 已组装 prompt(%d 字)，请求 LLM(%s) ...", len(prompt),
             MODEL_NAME)
    t0 = time.time()
    answer = make_llm().generate(prompt, temperature=0.3, max_tokens=800)
    log.info("[问答] LLM 返回 %d 字，耗时 %.1fs", len(answer), time.time() - t0)
    return answer


def run_ask(args) -> None:
    log = setup_logging("qa")
    print("\n" + ask(args.question, log))


def run_chat(args) -> None:
    log = setup_logging("qa")
    print("《西游记》问答（输入 q 退出）")
    while True:
        try:
            q = input("\n问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"q", "quit", "exit"}:
            break
        try:
            print("\n" + ask(q, log))
        except Exception as exc:
            log.error("回答失败: %s", exc)
    print("再见！")


# ----------------------------------------------------------- CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="西游记人物关系抽取与问答")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="抽取人物关系并构建图谱")
    p_build.add_argument("--chunks", type=int, default=100,
                         help="参与抽取的 chunk 数（均匀采样，默认 100）")
    p_build.add_argument("--workers", type=int, default=6,
                         help="并发 LLM 请求数")
    p_build.add_argument("--all", action="store_true", help="处理全部 chunk")
    p_build.add_argument("--no-alias", action="store_true",
                         help="跳过 LLM 别名归并（悟空/孙行者→孙悟空）")
    p_build.set_defaults(func=build)

    p_ask = sub.add_parser("ask", help="单次问答")
    p_ask.add_argument("question")
    p_ask.add_argument("--artifacts", metavar="DIR",
                       help="产物目录（默认 output/；可指向快照，如 data/v26.10.19）")
    p_ask.set_defaults(func=run_ask)

    p_chat = sub.add_parser("chat", help="交互式问答")
    p_chat.add_argument("--artifacts", metavar="DIR",
                        help="产物目录（默认 output/；可指向快照，如 data/v26.10.19）")
    p_chat.set_defaults(func=run_chat)

    args = parser.parse_args()
    if not API_KEY:
        sys.exit("请在 .env 中配置 API_KEY")
    if getattr(args, "artifacts", None):
        use_artifacts_dir(args.artifacts)
    args.func(args)


if __name__ == "__main__":
    main()
