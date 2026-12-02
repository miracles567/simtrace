import argparse
import asyncio
import sys
from pathlib import Path

from simtrace.evaluation import evaluate
from simtrace.evidence import runs
from simtrace.llm import ChatModel
from simtrace.mcp_client import open_tools
from simtrace.report import render_report
from simtrace.workflow import build_workflow


async def execute(args):
    if args.command == "runs":
        for run_id, run in runs().items():
            print(f"{run_id:10} {run.task} seed={run.seed} episodes={run.episodes}")
        return 0
    model = ChatModel.from_env() if args.command == "ask" and args.llm else None
    async with open_tools() as session:
        if args.command == "eval":
            return await evaluate(session)
        graph = build_workflow(session, model, refine=not args.question_only)
        state = await graph.ainvoke({
            "question": args.question.strip(), "candidate": args.run, "baseline": args.baseline,
        })
    report = render_report(state)
    if args.output:
        args.output.write_text(report, encoding="utf-8")
        print(args.output)
    else:
        print(report, end="")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Evidence-linked MuJoCo experiment triage")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("runs", help="List the bundled synthetic runs")
    commands.add_parser("eval", help="Evaluate question-only vs. telemetry-guided retrieval")
    ask = commands.add_parser("ask", help="Compare two runs and generate a Markdown report")
    ask.add_argument("question")
    ask.add_argument("--run", default="collision")
    ask.add_argument("--baseline", default="baseline")
    ask.add_argument("--llm", action="store_true", help="Enable query and diagnosis model agents")
    ask.add_argument("--question-only", action="store_true", help="Disable telemetry-guided retrieval")
    ask.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "ask":
        if not 1 <= len(args.question.strip()) <= 500:
            parser.error("question must contain between 1 and 500 characters")
        for run_id in (args.run, args.baseline):
            if run_id not in runs():
                parser.error(f"unknown run '{run_id}'; available runs: {', '.join(runs())}")
    try:
        return asyncio.run(execute(args))
    except (ValueError, RuntimeError, OSError, ExceptionGroup) as exc:
        print(f"SimTrace: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
