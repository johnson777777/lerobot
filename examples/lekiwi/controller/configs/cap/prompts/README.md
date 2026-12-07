# CaP prompts

Every prompt the code-as-policy controller sends is a plain-text file here (layout as PhysCaP's
`prompts/`). Edit a file to change what the model is told; no code change. Words in `{curly
brackets}` are filled in by `cap/prompts.py`; keep them. A literal brace is written `{{` / `}}`.

| File | When |
|---|---|
| `system.txt` | The system message of every call: robot, task, coding rules, API doc, reply format. |
| `robot.txt` | Which robot (fills `{robot}`). |
| `first_turn.txt` | The first user message: the start observation. |
| `turn.txt` | Every later user message: what the last program did, and the new observation. |
| `invalid_reply.txt` | The last reply broke the reply format. |
| `tasks/<task>/task.txt` | The task: scene, objective, the VLA sentences, techniques, constraints (fills `{task}`). |
| `tasks/<task>/coding_rules.txt` | How to write the programs (fills `{coding_rules}`). |

Filled from config, so the prompt and the code never disagree:
`{api_doc}` (cap/tools.py docstrings), `{vla_sentences}` (configs/categories.yaml),
`{standoffs}` and `{item_counts}` / `{container_list}` / `{seat_hints}` (configs/slots.yaml),
`{time_limit_s}` (task.time_limit_s), `{max_calls_per_turn}`, `{turn_timeout_s}` (cap:).
