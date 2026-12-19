"""Ontology 推理 demo：在《西游记》人物图谱快照上演示「规则 → 推理 → 动作」

与 xiyouji.py（GraphRAG：检索 + LLM 生成文本答案）对照，本脚本演示 ontology
的两个核心差异点：

  B. 隐性事实推导：规则推出图谱里原本不存在的新三元组，每条结论带证明链
     （法脉传递、世侄/世伯、护僧义务）
  A. 事件驱动动作：注入实时观察「唐僧被抓走」→ 推出「应营救」→ 自动执行
     动作：写回图谱(AssertAction) + 生成任务卡(CallAction) + 推送事件
     (EmitEventAction)

推理是纯符号计算（semantica.reasoning 的产生式规则引擎，前向链推理到不动点），
零 LLM 成本；除飞书推送（可选）外完全离线。数据来自 xiyouji.py build 的产物快照。

规则库（TBox）独立存放于规则文件（默认 rules/西游记.rules，--rules 可指定），
纯文本 DSL、带注释可直接编辑——规则是数据不是代码，引擎与领域知识解耦。

用法：
    uv run ontology_demo.py [--artifacts data/v26.10.19] [--rules 规则文件]
    uv run ontology_demo.py -i                             # 交互模式，逐步讲解

交互模式在每个演示步骤后暂停，暂停时可用命令：
    回车          继续下一步
    f [关键词]    查工作记忆中的事实（如 f 牛魔王；不带关键词显示条数）
    r             查看当前规则库（TBox）
    why 目标      现场证明一个目标（反向链），如 why 世侄(孙悟空, 红孩儿)
    h             帮助
    q             退出

第 3 步会请你现场「喊」一句实时观察（如「师父被白骨精抓走了」），脚本把它
形式化为事实再注入——模拟感知/NLU 层（真实系统里这一步可以用 LLM）。
营救规则命中时，CallAction 除写任务卡外还会推送飞书群告警
（读 .env 的 FEISHU_HOOK_URL，未配置则静默跳过；FEISHU_NOTIFY
为通知名单，默认只推「孙悟空」——任务卡对所有命中者都写，群告警只发名单内的人）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

# 与 xiyouji.py 同理：离线环境让 semantica 的可选组件快速失败、关进度条刷屏
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SEMANTICA_DISABLE_PROGRESS", "1")

from dotenv import dotenv_values

from semantica.kg import GraphBuilder
from semantica.semantic_extract.types import Entity, Relation
from semantica.reasoning import (
    Reasoner, Rule, AssertAction, CallAction, EmitEventAction,
)
from semantica.export import JSONExporter
from semantica.visualization import KGVisualizer

OUT = Path("output")
DERIVED_FILE = OUT / "ontology_demo_derived.json"
MISSION_FILE = OUT / "rescue_missions.md"
DEMO_KG_JSON = OUT / "ontology_demo_kg.json"
DEMO_KG_HTML = OUT / "ontology_demo_kg.html"
RULES_FILE = Path("rules/西游记.rules")   # 规则库（TBox）默认路径

# 飞书群机器人 webhook（可选）：营救规则命中时推送告警，
# 让「推理驱动动作」落到真实 IM 群里；未配置则静默跳过
_ENV = dotenv_values(".env")
FEISHU_HOOK_URL = _ENV.get("FEISHU_HOOK_URL", "")
# 飞书告警通知名单（逗号分隔）：规则对命中的每个「徒弟」都推导结论、写任务卡，
# 但推送到群只发名单内的人——推理（谁该去）与通知策略（打扰谁）分离
FEISHU_NOTIFY = [n.strip() for n in
                 _ENV.get("FEISHU_NOTIFY", "孙悟空").split(",") if n.strip()]

# 图谱采样未覆盖「七圣结义」章回，按原文人工断言两条事实——
# 本体系统里手工公理/事实断言是正规操作（assert），推理立即基于它工作
BOOK_FACTS = ["结义(孙悟空, 牛魔王)", "父子(牛魔王, 红孩儿)"]
EVENT_FACT = "抓走(白骨精, 唐僧)"      # 模拟实时观察到的事件
# 事件类谓词不从图谱快照加载，只认实时观察——否则快照里 17 条历史「抓走」
# 边会各触发一轮营救动作，淹没本次事件的演示效果
EVENT_PREDICATES = {"抓走"}

HELP = """  可用命令：
    回车          继续下一步
    f [关键词]    查工作记忆中的事实（如 f 牛魔王）
    r             查看当前规则库（TBox）
    why 目标      现场证明一个目标，如 why 世侄(孙悟空, 红孩儿)
    h             帮助
    q             退出"""


def step(no: int, title: str) -> None:
    print(f"\n{'=' * 66}\n[{no}] {title}\n{'=' * 66}")


def pred_args(f: str) -> tuple[str, list[str]]:
    """'pred(a, b)' -> ('pred', ['a', 'b'])"""
    head, _, rest = f.partition("(")
    return head, [a.strip() for a in rest.rstrip(")").split(",")]


def parse_observation(text: str) -> str | None:
    """口语观察 → 形式化事实（模拟感知/NLU 层，真实系统里这一步可用 LLM）

    「师父被白骨精抓走了」 → 抓走(白骨精, 唐僧)
    「牛魔王抓走了唐僧」   → 抓走(牛魔王, 唐僧)
    """
    t = text.replace("师傅", "师父")
    victim = "唐僧" if any(a in t for a in ("唐僧", "师父", "长老", "三藏")) else None
    m = re.search(r"被(.+?)抓", t) or re.search(r"(.+?)抓走", t)
    perp = m.group(1).strip("了把将，, ") if m else None
    if victim and perp and "抓" in t:
        return f"抓走({perp}, {victim})"
    return None


# ------------------------------------------------------- CallAction 执行器
def send_feishu(text: str) -> bool:
    """飞书群机器人 webhook 推送文本；未配置或失败只提示，不中断推理"""
    if not FEISHU_HOOK_URL:
        return False
    body = json.dumps({"msg_type": "text", "content": {"text": text}}).encode()
    req = urllib.request.Request(FEISHU_HOOK_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode())
        if result.get("code", result.get("StatusCode", 0)) == 0:
            return True
        print(f"    [CallAction] 飞书返回异常: {result}")
    except Exception as exc:
        print(f"    [CallAction] 飞书推送失败: {exc}")
    return False


def rescue_card(bindings: dict, reasoner: Reasoner) -> None:
    """规则命中时由 CallAction 调用：任务卡落盘 + 飞书群告警（模拟通知/工单系统）"""
    x, d = bindings.get("x", "?"), bindings.get("d", "?")
    card = (
        f"## 营救任务：{x} → 救唐僧\n"
        f"- 反派：{d}\n"
        f"- 推理依据：师徒({x}, 唐僧) ∧ 抓走({d}, 唐僧) ⇒ 应营救({x}, {d})\n"
        f"- 生成时间：{datetime.now():%F %T}\n"
    )
    with MISSION_FILE.open("a", encoding="utf-8") as fh:
        fh.write(card + "\n")
    print(f"    [CallAction] 任务卡已写入 {MISSION_FILE}：{x} 营救唐僧（反派 {d}）")
    if x not in FEISHU_NOTIFY:
        print(f"    [CallAction] 飞书告警跳过：{x} 不在通知名单 {FEISHU_NOTIFY}")
        return
    msg = (f"🚨 营救告警（ontology 推理自动触发）\n"
           f"{x}：师父唐僧被 {d} 抓走，请立即营救！\n"
           f"推理依据：师徒({x}, 唐僧) ∧ 抓走({d}, 唐僧) ⇒ 应营救({x}, {d})")
    if send_feishu(msg):
        print(f"    [CallAction] 飞书告警已推送 → 群机器人（{x} 营救唐僧）")


# 规则文件里 `ACTION call` 可引用的动作函数（名字 → 实现）。
# 新增动作 = 写函数 + 在此注册，规则文件里按名字引用即可
ACTION_FUNCS = {"rescue_card": rescue_card}


def parse_rules_file(path: Path) -> list:
    """解析规则文件（TBox）→ Reasoner.add_rule 接受的规则定义列表。

    语法（# 为注释，详见规则文件头部说明）：
        RULE <id> "<名称>"                      可选头部：声明一条带动作的规则
        IF <条件> AND ... THEN <结论>            规则体（与 semantica 原生字符串语法一致）
        ACTION assert <事实模板> [write_back]    断言新事实（write_back 则写回图谱）
        ACTION call <函数名>                     须已注册进 ACTION_FUNCS
        ACTION emit <事件名> [键=值 ...]          向订阅者推送事件
    """
    defs: list = []
    pending: dict | None = None

    def flush() -> None:
        nonlocal pending
        if pending:
            defs.append(Rule(rule_id=pending["id"], name=pending["name"],
                             conditions=pending["conditions"],
                             conclusion=pending["conclusion"],
                             actions=pending["actions"]))
            pending = None

    for ln, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            if re.match(r"(?i)RULE\s", line):
                flush()
                m = re.match(r'(?i)RULE\s+(\S+)\s+"?(.*?)"?\s*$', line)
                if not m:
                    raise ValueError('应写作: RULE <id> "<名称>"')
                pending = {"id": m.group(1), "name": m.group(2),
                           "conditions": [], "conclusion": "", "actions": []}
            elif re.match(r"(?i)IF\s", line):
                m = re.match(r"(?i)IF\s+(.+?)\s+THEN\s+(.+)$", line)
                if not m:
                    raise ValueError("应写作: IF <条件> AND ... THEN <结论>")
                if pending is None:
                    defs.append(line)      # 普通规则：原样交给 semantica 原生解析
                else:
                    pending["conditions"] = [
                        c.strip()
                        for c in re.split(r"(?i)\s+AND\s+", m.group(1))]
                    pending["conclusion"] = m.group(2).strip()
            elif re.match(r"(?i)ACTION\s", line):
                if pending is None:
                    raise ValueError("ACTION 必须跟在 RULE 头部及其 IF 行之后")
                toks = line.split()
                kind = toks[1].lower()
                if kind == "assert":
                    wb = toks[-1].lower() == "write_back"
                    fact = " ".join(toks[2:])
                    if wb:
                        fact = fact[:fact.rfind("write_back")].strip()
                    pending["actions"].append(
                        AssertAction(fact=fact, write_back=wb))
                elif kind == "call":
                    fname = toks[2]
                    if fname not in ACTION_FUNCS:
                        raise ValueError(f"未注册的动作函数 '{fname}'，"
                                         f"可用: {', '.join(ACTION_FUNCS)}")
                    pending["actions"].append(
                        CallAction(ACTION_FUNCS[fname], name=fname))
                elif kind == "emit":
                    payload = dict(kv.split("=", 1)
                                   for kv in toks[3:] if "=" in kv)
                    pending["actions"].append(
                        EmitEventAction(event=toks[2], payload=payload))
                else:
                    raise ValueError(
                        f"未知 ACTION 类型 '{kind}'（支持 assert/call/emit）")
            else:
                raise ValueError("无法识别的行（支持 RULE / IF...THEN / ACTION）")
        except Exception as exc:
            sys.exit(f"规则文件 {path} 第 {ln} 行有误: {exc}\n  > {raw.strip()}")
    flush()
    if not defs:
        sys.exit(f"规则文件 {path} 里没有规则")
    return defs


def main() -> None:
    ap = argparse.ArgumentParser(description="Ontology 推理 demo（规则→推理→动作）")
    ap.add_argument("--artifacts", default="data/v26.10.19",
                    help="产物目录（含 xiyouji_triples.json，默认 data/v26.10.19）")
    ap.add_argument("--rules", default=str(RULES_FILE),
                    help=f"规则文件（TBox），默认 {RULES_FILE}")
    ap.add_argument("-i", "--interactive", action="store_true",
                    help="交互模式：每步暂停，支持现场查事实/看规则/证明目标")
    args = ap.parse_args()

    triple_file = Path(args.artifacts) / "xiyouji_triples.json"
    if not triple_file.exists():
        sys.exit(f"未找到 {triple_file}，请先运行 uv run xiyouji.py build 或用 --artifacts 指定")
    rules_path = Path(args.rules)
    if not rules_path.exists():
        sys.exit(f"未找到规则文件: {rules_path}")
    triples = json.loads(triple_file.read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    for f in (MISSION_FILE,):
        if f.exists():
            f.unlink()

    # ---------------------------------------------------- 交互控制
    reasoner: Reasoner | None = None   # 第 1 步才创建；此前查询命令优雅空转
    derived_facts: set[str] = set()    # 供 cmd_why 区分「已派生」与「原始事实」

    def show_rules() -> None:
        if reasoner is None:
            print("  （演示尚未开始，推理器未创建——回车开始）")
            return
        if not reasoner.rules:
            print("  （规则库还是空的——规则在第 2 步加载）")
            return
        for rule in reasoner.rules:
            conds = " ∧ ".join(rule.conditions)
            acts = "".join(f"  [{type(a).__name__}]" for a in rule.actions)
            print(f"  - {conds}  ⇒  {rule.conclusion}{acts}")

    def cmd_facts(keyword: str = "") -> None:
        if reasoner is None:
            print("  （演示尚未开始，工作记忆为空——回车开始）")
            return
        facts = sorted(reasoner.facts)
        if not keyword:
            print(f"  工作记忆共 {len(facts)} 条事实，示例:")
            for f in facts[:8]:
                print(f"    {f}")
            print("    ...（f 关键词 可过滤，如 f 牛魔王）")
            return
        hits = [f for f in facts if keyword in f]
        print(f"  含「{keyword}」的事实 {len(hits)} 条:")
        for f in hits[:20]:
            print(f"    {f}")
        if len(hits) > 20:
            print(f"    ...（共 {len(hits)} 条）")

    def cmd_why(goal: str) -> None:
        if not goal:
            print("  用法: why 谓词(参数, 参数)，如 why 世侄(孙悟空, 红孩儿)")
            return
        if reasoner is None:
            print("  （演示尚未开始，无可证明——回车开始）")
            return
        try:
            res = reasoner.backward_chain(goal)
        except Exception as exc:
            print(f"  证明失败: {exc}")
            return
        if not res:
            print(f"  ✗ '{goal}' 无法证明（可用 f 关键词 检查事实的准确写法）")
            return
        if res.premises == [goal]:
            known = "推理已派生" if goal in derived_facts else "原始加载/断言"
            print(f"  ✓ '{goal}' 已是工作记忆中的已知事实（{known}），无需再推")
            return
        print(f"  ✓ '{goal}' 可证明:")
        if res.rule_used:
            print(f"    规则: {' ∧ '.join(res.rule_used.conditions)}"
                  f" ⇒ {res.rule_used.conclusion}")
        for prem in res.premises:
            print(f"    前提: {prem}")

    def pause(hint: str = "") -> None:
        """交互模式：暂停等待回车继续；暂停期间可执行查询/证明命令"""
        if not args.interactive:
            return
        while True:
            prompt = f"\n── {hint + ' | ' if hint else ''}回车继续  f查事实  r规则  why证明  q退出 ──> "
            try:
                cmd = input(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                sys.exit(0)
            if not cmd:
                return
            head, _, rest = cmd.partition(" ")
            head = head.lower()
            if head == "q":
                print("已退出。")
                sys.exit(0)
            elif head == "f":
                cmd_facts(rest.strip())
            elif head == "r":
                show_rules()
            elif head == "why":
                cmd_why(rest.strip())
            elif head == "h":
                print(HELP)
            else:
                print(f"  未知命令 '{cmd}'，输入 h 看帮助")

    print("Ontology 推理 demo：规则 → 推理 → 动作（数据: %s）" % triple_file)
    if args.interactive:
        print("交互模式：每步暂停，试试看查事实/看规则/证明目标。")
        print(HELP)
    pause("开始")

    # ---------------------------------------------------- 1. 事实基座 (ABox)
    step(1, "事实基座（ABox·实例层）：加载图谱快照")

    def person(name: str) -> Entity:
        return Entity(text=name, label="PERSON", start_char=0,
                      end_char=len(name), confidence=1.0)

    names = {t["subject"] for t in triples} | {t["object"] for t in triples}
    graph = GraphBuilder(merge_entities=False).build({
        "entities": [person(n) for n in sorted(names)],
        "relationships": [
            Relation(subject=person(t["subject"]), predicate=t["predicate"],
                     object=person(t["object"]), confidence=t["count"])
            for t in triples],
    })
    edges_before = len(graph["relationships"])

    # write_back 目标：带 .entities/.relationships 属性的视图（推理产物写回图谱）
    kg_view = SimpleNamespace(entities=graph["entities"],
                              relationships=graph["relationships"])
    reasoner = Reasoner(knowledge_graph=kg_view, provenance=True)
    skipped = 0
    for t in triples:
        if t["predicate"] in EVENT_PREDICATES:
            skipped += 1
            continue
        reasoner.add_fact(f"{t['predicate']}({t['subject']}, {t['object']})")
    for f in BOOK_FACTS:
        reasoner.add_fact(f)
    print(f"  三元组 {len(triples)} 条（{skipped} 条「{'、'.join(EVENT_PREDICATES)}」类"
          f"历史事件不加载，事件只认实时观察）+ 原文补充事实 {len(BOOK_FACTS)} 条")
    print(f"  工作记忆共 {len(reasoner.facts)} 条事实")
    print("  关注点：这一层就是普通 KG——只有事实，没有任何『为什么』和『该怎么办』")
    pause("试试 f 唐僧 或 f 牛魔王")

    # ---------------------------------------------------- 2. 规则库 (TBox)
    step(2, f"规则库（TBox·概念层）——从 {rules_path} 加载")
    for rule_def in parse_rules_file(rules_path):
        reasoner.add_rule(rule_def)
    show_rules()
    print("  关注点：规则是数据不是代码——TBox 独立存放在规则文件里，")
    print("        编辑后重跑即生效；最后一条挂了三个动作，推理命中即执行")
    print("        （写回图谱/任务卡+飞书/事件），这是『懂规则』的含义")
    pause()

    # ---------------------------------------------------- 3. 事件注入
    step(3, "事件注入：实时观察（图谱之外的事实来源）")
    events: list[tuple[str, dict]] = []
    reasoner.on_event(lambda name, payload: events.append((name, payload)))

    # 事件来自「外部世界」：交互模式下现场喊一句口语，最小解析把它形式化
    # 成事实再注入——模拟感知/NLU 层（真实系统里这一步可以用 LLM）
    print("  真实系统的事实不只来自图谱，还有实时观察（监控告警/传感器/人的一句话）。")
    if args.interactive:
        while True:
            try:
                obs = input("\n  请喊出观察到的事件（如「师父被白骨精抓走了」，q 退出）> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                sys.exit(0)
            if obs.lower() in {"q", "quit", "exit"}:
                print("已退出。")
                sys.exit(0)
            if not obs:
                continue
            event_fact = parse_observation(obs)
            if event_fact:
                print(f"\n  口语观察: 「{obs}」")
                print(f"  形式化为: {event_fact}   ← 感知/NLU 层的职责（demo 用最小解析保持离线）")
                break
            print("  ⚠ 无法形式化成「抓走」事件，换种说法（如：师父被XX抓走了 / XX抓走了唐僧）")
    else:
        obs = "师父被白骨精抓走了"
        event_fact = parse_observation(obs) or EVENT_FACT
        print(f"  模拟观察输入: 「{obs}」 → 形式化: {event_fact}")

    reasoner.add_fact(event_fact)
    _, ev_args = pred_args(event_fact)
    demon = ev_args[0] if ev_args else "白骨精"
    print(f"  事件: {event_fact} → 进入工作记忆，等待规则匹配")

    # 目标驱动的反向链：先不做全量推理，直接证明一个目标。
    # 与第 4 步的数据驱动前向链形成对照（backward 纯证明、无副作用）
    goal = f"应营救(孙悟空, {demon})"
    try:
        why = reasoner.backward_chain(goal)
        if why:
            print(f"\n  反向链（目标驱动）：'{goal}' 可证明 ✓")
            if why.rule_used:
                print(f"    规则: {' ∧ '.join(why.rule_used.conditions)}"
                      f" ⇒ {why.rule_used.conclusion}")
            for prem in why.premises:
                print(f"    前提: {prem}")
        else:
            print(f"\n  反向链（目标驱动）：'{goal}' 无法证明")
    except Exception as exc:
        print(f"  反向链跳过: {exc}")
    print("  关注点：反向链=『为什么会这样』按需证明；下一步前向链=『还能推出什么』全量推导")
    pause("试试看 why 任意目标，如 why 护僧义务(孙悟空)")

    # ---------------------------------------------------- 4. 前向链推理
    step(4, "前向链推理（forward chaining 至不动点，纯符号计算）")
    t0 = datetime.now()
    results = reasoner.forward_chain()
    derived = [r.conclusion for r in results]
    derived_facts.update(derived)
    by_pred: dict[str, int] = {}
    self_loops = 0
    for c in derived:
        p, a = pred_args(c)
        by_pred[p] = by_pred.get(p, 0) + 1
        if len(a) == 2 and a[0] == a[1]:
            self_loops += 1
    print(f"  推出新事实 {len(derived)} 条（耗时 {(datetime.now() - t0).total_seconds():.2f}s）:")
    for p, n in sorted(by_pred.items(), key=lambda kv: -kv[1]):
        print(f"    {p}: {n} 条")

    proof = {r.conclusion: r for r in results}
    print("\n  证明链（每条结论都可追溯，LLM 生成做不到这一点）:")
    for g in (f"应营救(孙悟空, {demon})", "世侄(孙悟空, 红孩儿)",
              "世伯(红孩儿, 孙悟空)", "法脉(猪悟能, 孙悟空)"):
        r = proof.get(g)
        if r:
            print(f"    ▸ {g}")
            print(f"      规则: {' ∧ '.join(r.rule_used.conditions)} ⇒ {r.rule_used.conclusion}")
            for prem in r.premises:
                print(f"      前提: {prem}")

    if self_loops:
        print(f"\n  ⚠ 发现 {self_loops} 条自环噪声（如 法脉(唐僧, 唐僧)，源于双向师徒边）；")
        print("    另外「全真」是抽取噪声（并非唐僧徒弟），却也如实地获得了营救义务——")
        print("    垃圾进垃圾出，推理不会撒谎。关注点：本体需要「师徒不可自反」这类")
        print("    公理约束 + 数据校验来治理；KG 只是存储，不会告诉你数据违反了什么。")
    DERIVED_FILE.write_text(
        json.dumps([{"fact": r.conclusion,
                     "rule": r.rule_used.name if r.rule_used else None,
                     "premises": r.premises,
                     "confidence": r.confidence} for r in results],
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  派生事实（含证明链）已保存: {DERIVED_FILE}")
    pause("试试 why 世侄(孙悟空, 红孩儿) 或 f 法脉")

    # ---------------------------------------------------- 5. 动作执行日志
    step(5, "动作执行：ontology 的『手脚』（GraphRAG 只能输出文本答案）")
    for entry in reasoner.action_log:
        print(f"    [{entry['action']}] 规则 {entry['rule_id']} → {entry['description']}")
    for name, payload in events:
        b = payload.get("bindings", {})
        print(f"    [EmitEventAction] {name} | {payload.get('mission')}"
              f" | x={b.get('x')}, d={b.get('d')}")
    print(f"  事件推送 {len(events)} 次；任务卡 {MISSION_FILE}"
          f"（{'已生成' if MISSION_FILE.exists() else '无'}）；飞书告警 "
          f"{'已配置（随每次命中推送）' if FEISHU_HOOK_URL else '未配置 FEISHU_HOOK_URL，跳过'}")
    pause()

    # ---------------------------------------------------- 6. 写回图谱
    step(6, "推理产物写回图谱并导出（AssertAction write_back=True）")
    edges_after = len(graph["relationships"])
    print(f"  边数: {edges_before} → {edges_after}"
          f"（+{edges_after - edges_before} 条推理产生的「营救任务」边）")
    JSONExporter().export_knowledge_graph(graph, DEMO_KG_JSON)
    print(f"  导出: {DEMO_KG_JSON}")
    try:
        KGVisualizer().visualize_network(graph, output="interactive",
                                         file_path=DEMO_KG_HTML)
        print(f"  可视化: {DEMO_KG_HTML}（浏览器打开，找「营救任务」边）")
    except Exception as exc:
        print(f"  可视化跳过: {exc}")
    pause()

    # ---------------------------------------------------- 7. 总结对照
    step(7, "KG vs GraphRAG vs Ontology")
    print(f"""
  知识图谱 KG      存事实       {len(triples)} 条三元组（xiyouji.py build 抽取）
  GraphRAG         给答案       检索+LLM 生成文本（xiyouji.py ask），
                               不保证一致/可穷尽，输出止于文本
  Ontology         懂规则       本次推理: 派生 {len(derived)} 条新事实（带证明链）
                               + 暴露 {self_loops} 条一致性噪声（待公理约束）
                               + 执行 {len(reasoner.action_log)} 个动作
                               （写回图谱/任务卡/事件推送）

  一句话：KG 是数据库，GraphRAG 是检索器，Ontology 是会推理、能证明、
  可驱动动作的规则系统。""")
    if args.interactive:
        pause("演示结束，仍可继续 f/r/why 提问")
        print("演示结束，再见！")


if __name__ == "__main__":
    main()
