"""Live parameter panel (Tk, own thread) for run_servo.py --gui: sliders write straight into the running config
objects, so a change applies from the next control tick / chunk request without reloading the model."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Param:
    name: str
    lo: float
    hi: float
    step: float
    get: Callable[[], float]
    set: Callable[[float], None]
    help: str = ""


def start_tuner(params: list[Param], status: Callable[[], str], title: str = "LeKiwi servo tuning") -> None:
    """Open the panel in a daemon thread (all Tk calls stay in that thread). Each change is printed, to copy into
    configs/local.yaml once it works."""

    def ui() -> None:
        import tkinter as tk  # noqa: PLC0415

        root = tk.Tk()
        root.title(title)
        for row, p in enumerate(params):
            tk.Label(root, text=p.name, anchor="w").grid(row=2 * row, column=0, sticky="w", padx=8)
            tk.Label(root, text=p.help, fg="grey", anchor="w").grid(row=2 * row + 1, column=0, columnspan=2,
                                                                     sticky="w", padx=8)

            def changed(v: str, p: Param = p) -> None:
                val = float(v)
                if val != p.get():
                    p.set(val)
                    print(f"[tune] {p.name} = {val:g}", flush=True)

            s = tk.Scale(root, from_=p.lo, to=p.hi, resolution=p.step, orient="horizontal", length=320,
                         command=changed)
            s.set(p.get())
            s.grid(row=2 * row, column=1, padx=8)
        lbl = tk.Label(root, text="", font=("monospace", 11), anchor="w", justify="left")
        lbl.grid(row=2 * len(params), column=0, columnspan=2, sticky="w", padx=8, pady=8)

        def tick() -> None:
            try:
                lbl.config(text=status())
            except Exception as e:  # noqa: BLE001  a status read must never kill the panel
                lbl.config(text=f"status: {e}")
            root.after(500, tick)

        tick()
        root.mainloop()

    threading.Thread(target=ui, daemon=True, name="servo-tuner").start()
