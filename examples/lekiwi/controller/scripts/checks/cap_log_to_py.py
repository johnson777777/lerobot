#!/usr/bin/env python
"""FREE. Turn CaP run logs (logs/cap/<run_id>.jsonl) into folders of Python files, one per turn,
to read the programs the model wrote in an editor:

    outputs/cap_code/<run_id>/
        README.md              run summary: model, environment, result, one line per turn
        system_prompt.md       the full system prompt the model got
        turn_01.py ...         the model's reasoning (comment), its program, then the printed
                               output, errors and tool calls (comments)

    python scripts/checks/cap_log_to_py.py                 # every log in logs/cap/
    python scripts/checks/cap_log_to_py.py logs/cap/cap_sort-ae1127.jsonl
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def comment(text: str, width: int = 0) -> str:
    lines = (text or "").rstrip().splitlines() or [""]
    return "\n".join(f"# {ln}".rstrip() for ln in lines)


def reasoning(reply: str) -> str:
    """The model's text before CONTINUE / FINISH and the code block."""
    head = (reply or "").split("```")[0]
    keep = [ln for ln in head.splitlines() if ln.strip() not in ("CONTINUE", "FINISH")]
    return "\n".join(keep).strip()


def short(x: object, n: int = 300) -> str:
    s = json.dumps(x, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."


def convert(log: Path, out_root: Path) -> Path:
    lines = [json.loads(ln) for ln in log.read_text().splitlines() if ln.strip()]
    start = next((e for e in lines if e.get("kind") == "start"), {})
    turns = [e for e in lines if e.get("kind") != "start" and e.get("turn") is not None]
    ends = [e for e in lines if e.get("kind") not in ("start", None) and e.get("turn") is None]
    run_id = start.get("run_id") or log.stem
    d = out_root / run_id
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("turn_*.py"):
        old.unlink()

    if start.get("system"):
        (d / "system_prompt.md").write_text(start["system"] + "\n")
    when = datetime.fromtimestamp(float(start["ts"])).strftime("%Y-%m-%d %H:%M") if start.get("ts") else "?"
    cost = next((e.get("cost_usd") for e in reversed(lines) if e.get("cost_usd") is not None), None)
    readme = [f"# {run_id}", "",
              f"- started: {when}",
              f"- model: {start.get('llm', '?')}",
              f"- environment: {start.get('environment', '?')}",
              f"- turns: {len(turns)}",
              f"- cost: {'US$ %.4f' % cost if cost is not None else 'n/a'}"]
    for e in ends:
        readme.append(f"- end: {short({k: v for k, v in e.items() if k not in ('ts',)}, 600)}")
    readme += ["", "| turn | decision | time (s) | tool calls | first line of output |", "|---|---|---|---|---|"]

    for e in turns:
        n = int(e["turn"])
        calls = e.get("calls") or []
        body = [
            f'"""Turn {n} of {run_id} ({e.get("decision", "?")}, {e.get("elapsed_s", "?")} s into the run).',
            "Model reasoning, program, then what it printed and the tool calls it made.",
            '"""',
            "",
            "# ---- model reasoning " + "-" * 50,
            comment(reasoning(e.get("reply", ""))),
            "",
            "# ---- program " + "-" * 58,
            (e.get("code") or "# (no program: the model replied FINISH)").rstrip(),
            "",
            "# ---- printed output " + "-" * 51,
            comment(e.get("stdout") or "(nothing)"),
        ]
        if e.get("stderr"):
            body += ["", "# ---- errors " + "-" * 59, comment(e["stderr"])]
        if calls:
            body += ["", f"# ---- tool calls ({len(calls)}) " + "-" * 50]
            for c in calls:
                res = c.get("error") or c.get("result")
                body.append(comment(f"{c.get('tool')}({short(c.get('args'), 120)}) -> {short(res)}"))
        (d / f"turn_{n:02d}.py").write_text("\n".join(body) + "\n")
        first = ((e.get("stdout") or e.get("stderr") or "").strip().splitlines() or [""])[0]
        first = first.replace("|", "\\|")[:100]
        readme.append(f"| [{n}](turn_{n:02d}.py) | {e.get('decision', '?')} | {e.get('elapsed_s', '?')} "
                      f"| {len(calls)} | {first} |")
    (d / "README.md").write_text("\n".join(readme) + "\n")
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", help="run logs (default: every logs/cap/*.jsonl)")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "cap_code"))
    a = ap.parse_args()
    logs = [Path(p) for p in a.logs] or sorted((ROOT / "logs" / "cap").glob("*.jsonl"))
    for log in logs:
        d = convert(log, Path(a.out))
        print(f"{d}  ({len(list(d.glob('turn_*.py')))} turns)")


if __name__ == "__main__":
    main()
