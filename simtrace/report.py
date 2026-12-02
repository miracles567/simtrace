def render_report(state):
    pair = state["pair"]
    candidate, baseline = pair.candidate, pair.baseline
    query = " ".join(state["search_query"].replace("`", "").split())
    success_delta = 100 * (candidate.successes / candidate.episodes -
                           baseline.successes / baseline.episodes)
    latency_delta = 100 * (candidate.median_inference_ms / baseline.median_inference_ms - 1)
    lines = [
        "# SimTrace 实验排障报告",
        "",
        f"合成样例 · {candidate.task} · seed {candidate.seed} · 每组 {candidate.episodes} episode",
        "",
        "## 运行对比 [RUN]",
        "",
        f"| 指标 | {pair.baseline_id} | {pair.candidate_id} | 变化 |",
        "| --- | ---: | ---: | ---: |",
        f"| 成功率 | {baseline.successes / baseline.episodes:.0%} | "
        f"{candidate.successes / candidate.episodes:.0%} | {success_delta:+.1f} pp |",
        f"| 碰撞失败回合数 | {baseline.collision_failures} | {candidate.collision_failures} | "
        f"{candidate.collision_failures - baseline.collision_failures:+d} |",
        f"| 超时回合数 | {baseline.timeouts} | {candidate.timeouts} | "
        f"{candidate.timeouts - baseline.timeouts:+d} |",
        f"| 推理延迟中位数 | {baseline.median_inference_ms:g} ms | "
        f"{candidate.median_inference_ms:g} ms | {latency_delta:+.1f}% |",
        f"| 平均前向调用 | {baseline.mean_forward_calls:g} | {candidate.mean_forward_calls:g} | "
        f"{candidate.mean_forward_calls - baseline.mean_forward_calls:+g} |",
        "",
        "## 排查建议",
        "",
    ]
    for suggestion in state["suggestions"]:
        refs = " ".join(f"[{ref}]" for ref in suggestion.references)
        lines.append(f"- **{suggestion.hypothesis}**。{suggestion.next_check} {refs}")
    if not state["suggestions"]:
        lines.append("当前问题与样例手册的匹配证据不足。可补充失败表现、配置或回合日志。")
    lines.extend(["", "## 引用的手册片段", ""])
    for passage in state["passages"]:
        lines.append(f"- [{passage.id}] **{passage.title}**。{passage.body}")
    lines.extend(["", "## 工作流", "",
                  f"- 运行对比和初次手册检索并行调用 MCP。检索模式 `{state['search_mode']}`。",
                  f"- 初次检索词 `{query}`。"])
    if state["refined_query"]:
        lines.append(f"- 根据遥测追加检索 `{state['refined_query']}`。")
    lines.append(f"- 报告模式 `{state['report_mode']}`。")
    return "\n".join(lines) + "\n"
