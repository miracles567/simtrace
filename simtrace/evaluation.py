from simtrace.evidence import load_data
from simtrace.workflow import build_workflow

# Synthetic labels encode which manual entry is most relevant for each scenario.
CASES = (
    ("collision", "为什么这次成功率突然掉了？", "M01"),
    ("collision", "碰撞失败变多，应该查什么？", "M01"),
    ("collision", "What changed after replacing the asset?", "M01"),
    ("timeout", "机器人怎么一直没完成任务？", "M03"),
    ("timeout", "回合超时，如何检查终止条件？", "M03"),
    ("timeout", "The policy sometimes does not finish. Where should I look?", "M03"),
    ("slow", "同一任务为什么要花更久？", "M02"),
    ("slow", "推理延迟和前向调用为什么上升？", "M02"),
    ("slow", "The candidate is slower. What do we measure next?", "M02"),
    ("steady", "怎么检查相机外参和坐标系？", "M04"),
    ("steady", "不可比的随机种子如何复现？", "M05"),
    ("steady", "物理步进和求解器变慢如何排查？", "M06"),
)


async def evaluate(session):
    graph = build_workflow(session)
    known_ids = {passage["id"] for passage in load_data("manual.json")}
    scores = {"question": [0, 0, 0], "telemetry": [0, 0, 0]}
    reported = valid = 0
    print("run        label  question top3  telemetry top3")
    for run, question, expected in CASES:
        state = await graph.ainvoke({"question": question, "candidate": run, "baseline": "baseline"})
        initial = [passage.id for passage in state["initial"]]
        refined = [passage.id for passage in state["passages"]]
        print(f"{run:10} {expected:5}  {','.join(initial) or '-':13}  {','.join(refined) or '-'}")
        for key, ranking in (("question", initial), ("telemetry", refined)):
            if expected in ranking:
                rank = ranking.index(expected) + 1
                scores[key][0] += rank == 1
                scores[key][1] += 1
                scores[key][2] += 1 / rank
        for suggestion in state["suggestions"]:
            refs = set(suggestion.references)
            reported += 1
            valid += "RUN" in refs and bool(refs - {"RUN"}) and (
                refs - {"RUN"} <= set(refined) & known_ids
            )
    print(f"\nSynthetic labeled cases: {len(CASES)}")
    for key, (top_one, top_three, reciprocal_rank) in scores.items():
        print(f"{key:10} Hit@1={top_one}/{len(CASES)}  Hit@3={top_three}/{len(CASES)}  "
              f"MRR@3={reciprocal_rank / len(CASES):.3f}")
    print(f"Suggestions with valid reference IDs: {valid}/{reported}")
    return 0 if valid == reported and reported else 1
