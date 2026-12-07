#!/usr/bin/env python
"""PAID (one tiny call). Is OpenRouter reachable with our key and model?

    python scripts/checks/openrouter_ping.py --yes
"""

from __future__ import annotations

import argparse
import time

from _common import config, openrouter, paid_guard, report_cost

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--yes", action="store_true")
a = ap.parse_args()
paid_guard(a, "one short OpenRouter call")
llm = openrouter(config(), max_tokens=400, temperature=0.0)
t = time.monotonic()
out = llm.complete([{"role": "user", "content": "Reply with exactly the word PONG."}])
print(f"reply: {out.strip()!r}  ({time.monotonic() - t:.1f} s)  {'OK' if 'PONG' in out.upper() else 'UNEXPECTED'}")
report_cost(llm)
