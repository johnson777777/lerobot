"""Auto sorting for the LeKiwi: Claude Haiku looks at the cameras and drives the base; the VLA does the arm.
Loop: find an object (screw / tool / marker) -> line it up in front of the gripper -> VLA grab -> Claude checks the
grasp (if it failed: return the arm home, nudge the base, try again, max 3 tries) -> find the matching bin ->
line up -> VLA place -> next object. One full turn without finding anything, or a failure it can't fix -> pause and
wait for the operator (press Auto again to resume). Any drive key or "Stop auto" takes over at once.
Runs inside rollout_gui.py (needs a loaded rollout: frames come from the rollout child via /dev/shm).
Needs ANTHROPIC_API_KEY in the environment of the GUI. Haiku can consult a stronger advisor model (advisor tool,
beta) when it is unsure; the cost of every call is added up from the token usage at list prices (an estimate)."""
import base64, json, os, socket, threading, time
from typing import Literal

from pydantic import BaseModel

MODELS = {"sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5"}  # sonnet: smarter, ~20x the price of haiku
MODEL = MODELS["sonnet"]
ADVISOR = "claude-opus-5-5"  # consulted only when unsure (max once per decision)
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), ADVISOR: (4.00, 20.00)}  # USD / MTok in, out
FRAME = "/dev/shm/lekiwi_{}.jpg"  # written by the rollout child (rollout_gui.py --child), ~5 Hz
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "auto_ref")  # frames from lekiwi-comp episodes
ITEMS = {  # object -> (grab instruction, place instruction, bin) = the 6 training tasks
    "screw": ("Grab the screw", "Place the screw in the green box", "green box"),
    "tool": ("Pick up the tool", "Place the tool in the blue box", "blue box"),
    "marker": ("Grasp the marker", "Place the marker in the white bin", "white bin")}
# base pulses: (x m/s, y m/s, theta deg/s, seconds); signs as in rollout_gui KEYS (x forward, y left, theta left)
MOVES = {"forward": (0.1, 0, 0, 0.4), "back": (-0.1, 0, 0, 0.4), "left": (0, 0.1, 0, 0.4), "right": (0, -0.1, 0, 0.4),
         "turn_left": (0, 0, 30, 0.3), "turn_right": (0, 0, -30, 0.3), "search": (0, 0, 60, 0.5),
         "search_right": (0, 0, -60, 0.5)}  # turns ~9°, search ~30°
MOVE_TEXT = {"forward": "前進 ~4 cm", "back": "後退 ~4 cm", "left": "左移 ~4 cm", "right": "右移 ~4 cm",
             "turn_left": "左轉 ~9°", "turn_right": "右轉 ~9°", "search": "原地左轉 ~30° 找東西",
             "search_right": "原地右轉 ~30° 找東西", "ready": "到位，停"}
OPPOSITE = {"forward": "back", "back": "forward", "left": "right", "right": "left", "turn_left": "turn_right", "turn_right": "turn_left"}
GRAB = Literal["Grab the screw", "Pick up the tool", "Grasp the marker"]
PLACE = Literal["Place the screw in the green box", "Place the tool in the blue box", "Place the marker in the white bin"]
SEARCH_DEG = 360
MAX_STEPS = 40  # moves in one approach without getting into position -> give up (stops endless back-and-forth)  # one full turn without seeing the target -> wait for the operator
GRAB_TRIES, VLA_TIMEOUT, CHECK_EVERY = 3, 10.0, 2.5  # demos: grab median 7 s (p90 10 s), place <= 9 s
MAX_CREDIT = 5.0  # USD per run (since the program started): no more Claude calls after this

SYSTEM = """You guide a small mobile robot (LeKiwi: omni-wheel base + one arm with a white two-finger gripper).
Every request has two live camera images:
- FRONT camera: low on the robot, looks forward. The white V-shaped gripper hangs at the top of this image.
  Far objects and the bins (green box, blue box, white mesh bin) are seen here. Image left = robot left.
- WRIST camera: on the gripper, looks down at the floor. The gripper fingers are at the RIGHT edge of this image;
  the LEFT part of the image is the floor in front of the gripper.
Work area: the dark blue-gray floor mat. Only objects lying ON that mat count; ignore anything off the mat
(wooden floor, chairs, people, walls). Keep the robot on the mat: if the mat edge is close ahead, turn instead of
driving forward. The job is to clear the mat: every object on it, outside the bins, goes into its bin.
Object classes: "screw" = a small metal screw. "marker" = a whiteboard marker (red cap or blue cap, white label). "tool" = EVERY other object on the mat (screwdriver, pliers, scissors, wrench, anything else).
Objects already INSIDE a bin (green box, blue box, white mesh bin) are finished: never target or grab them, ignore
them while searching. Only go for objects lying on the floor OUTSIDE the bins, and put them into the bins.
When several such objects are visible, always go for the NEAREST one to the robot right now (one in the WRIST
image first; otherwise the one lowest in the FRONT image) and keep that target until it is grabbed.
You choose the instruction for the arm's VLA policy yourself, but ONLY from the six it was trained on:
  Grab the screw / Pick up the tool / Grasp the marker /
  Place the screw in the green box / Place the tool in the blue box / Place the marker in the white bin
Reference images from successful demonstrations are given when useful. Answer only with the requested JSON; keep "reason" under 12 words.
If you are unsure (you cannot tell which object it is, whether it is in position, or whether a grasp or drop
succeeded), consult the advisor once before answering. Do not consult it for clear cases."""

Target = Literal["screw", "tool", "marker", "green box", "blue box", "white bin", "none"]


class Seen(BaseModel):
    name: Literal["screw", "tool", "marker", "green box", "blue box", "white bin"]
    side: Literal["left", "center", "right"]  # where in the FRONT image (or WRIST image for small objects)


class Nav(BaseModel):
    target: Target  # what the robot is approaching ("none" if nothing useful is visible)
    seen: list[Seen]  # every object on the mat (outside the bins) and every bin visible now, target included
    action: Literal["ready", "forward", "back", "left", "right", "turn_left", "turn_right", "search"]
    instruction: GRAB | Literal["none"]  # grab instruction for the object in position ("none" when not grabbing)
    reason: str


class Held(BaseModel):
    holding: Literal["screw", "tool", "marker", "none"]
    reason: str


class Choose(BaseModel):
    instruction: PLACE
    reason: str


class Check(BaseModel):
    ok: bool
    reason: str


def cost(usage, model=MODEL):
    """USD for one response. usage.iterations (when present) lists every sampling step, advisor ones with their model."""
    total = 0.0
    for it in getattr(usage, "iterations", None) or [usage]:
        if getattr(it, "type", None) == "compaction":
            continue
        pin, pout = PRICE.get(str(getattr(it, "model", None) or model), PRICE[ADVISOR])  # unknown model: priced high
        total += (it.input_tokens + 1.25 * (it.cache_creation_input_tokens or 0) + 0.1 * (it.cache_read_input_tokens or 0)) * pin / 1e6
        total += it.output_tokens * pout / 1e6
    return total


def img(path):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.standard_b64encode(open(path, "rb").read()).decode()}}


def ref(name, *tags):
    return [img(os.path.join(REF, f"{name}_{t}.jpg")) for t in tags]


def CATALOG():  # every object in the training data (lekiwi-comp), shown before each question
    return [{"type": "text", "text": "Catalog of every object in the training data, WRIST camera. Top row: held in the gripper; "
                                     "bottom row: the same object lying on the floor at the start of a demo. Any object not shown "
                                     "here is also a 'tool'."}, img(os.path.join(REF, "catalog.jpg"))]


def HELD_REFS():
    return [{"type": "text", "text": "Reference — the gripper holding each object (screw, tool, marker), WRIST then FRONT camera:"},
            *ref("screw_grab", "end_wrist", "end_front"), *ref("tool_grab", "end_wrist", "end_front"), *ref("marker_grab", "end_wrist", "end_front"),
            {"type": "text", "text": "Reference — EMPTY gripper, WRIST camera (closed, and not fully closed). The thin dark "
                                     "line or small gap where the fingertips meet is NOT a screw:"},
            *ref("screw_grab", "start_wrist"), *ref("tool_place", "end_wrist"), img(os.path.join(REF, "empty_real_wrist.jpg"))]


HELD_Q = ("Is the gripper holding an object right now? Compare with the references. Held = in the WRIST image the "
          "object lies across the fingers at the right edge, big and close like a reference; that alone is enough (a held "
          "screw is too small to see in the FRONT image). The FRONT image can confirm: a held tool or marker is lifted near "
          "the white gripper at the top. Objects lying on the floor away from the fingers are NOT held. "
          "A held SCREW is a metal rod that clearly sticks out to the LEFT of the fingertips (about a quarter of the "
          "image width) with a round head; a short dark line or gap at the fingertips is just the empty fingers. "
          "If you are not sure, answer 'none'. holding = that object, or 'none' if the gripper is empty.")


class AutoPilot:
    """send(line): write a rollout command; log(text): GUI log; port: UDP port of the rollout child's base input."""

    def __init__(self, send, log, port, ask=None):
        self.send, self.log, self.port = send, log, port
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.stop_flag, self.thread, self.state = threading.Event(), None, "idle"
        self.spent, self.advisor_calls = 0.0, 0  # USD estimate and advisor consultations since the GUI started
        self.max_credit = MAX_CREDIT
        self.placed = {}  # object -> number confirmed in a bin this run
        self.holding = None  # object grabbed and not yet confirmed placed (survives pauses)
        self.hint = None  # object it was going for before it had to place something first: preferred next
        self.done = False  # a full turn found nothing on the mat with an empty hand: job finished
        self.at_home = False  # arm in the launch pose (it does not block the FRONT camera); unknown at start
        self.operator_stop, self.moved_at, self.save_dir, self.n_dec = False, 0.0, None, 0  # save_dir: frames + answer per decision
        self.ask = ask or self._ask_claude  # tests inject a fake
        self.model = MODEL
        self.heading = 0.0  # deg, + = left, summed from turn commands (shortcut: ignores wheel slip and sideways moves)
        self.memory = {}  # name -> heading where it was last seen, to turn back to it instead of searching

    # ---- control ----
    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_flag.clear(); self.operator_stop = False; self.done = False; self.at_home = False  # someone may have moved the arm meanwhile
        self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()

    def stop(self, why="stopped by operator"):
        if self.thread and self.thread.is_alive():
            self.operator_stop = True; self.stop_flag.set(); self.log(f"[auto] {why}")

    def summary(self):
        n = sum(self.placed.values())
        return f"本次放進 {n} 個" + (f"：{', '.join(f'{k} {v}' for k, v in self.placed.items())}" if n else "") + f"，花費 ${self.spent:.4f}"

    def running(self):
        return bool(self.thread and self.thread.is_alive())

    # ---- helpers ----
    def _wait(self, s):
        if self.stop_flag.wait(s):
            raise InterruptedError

    def _move(self, name):
        x, y, th, secs = MOVES[name]
        self.heading = (self.heading + th * secs) % 360
        end = time.monotonic() + secs
        while time.monotonic() < end:
            self.udp.sendto(json.dumps({"x.vel": x, "y.vel": y, "theta.vel": th}).encode(), ("127.0.0.1", self.port))
            self._wait(1 / 30)
        for _ in range(5):  # explicit stop, then let the camera catch up with the new pose
            self.udp.sendto(json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}).encode(), ("127.0.0.1", self.port))
            self._wait(1 / 30)
        self.moved_at = time.time()

    def _frames(self):
        paths = [FRAME.format(c) for c in ("front", "wrist")]
        t0 = time.monotonic()  # use frames taken after the last move stopped (+0.2 s for the robot to settle)
        while time.monotonic() - t0 < 1.5 and min(os.path.getmtime(p) if os.path.exists(p) else 0 for p in paths) < self.moved_at + 0.2:
            self._wait(0.05)
        age = time.time() - min(os.path.getmtime(p) if os.path.exists(p) else 0 for p in paths)
        if age > 2:
            raise RuntimeError("no fresh camera frames — is the rollout loaded?")
        return [{"type": "text", "text": "FRONT camera now:"}, img(paths[0]), {"type": "text", "text": "WRIST camera now:"}, img(paths[1])]

    def _ask_claude(self, content, schema):
        if self.spent >= self.max_credit:
            raise RuntimeError(f"本次花費已達上限 ${self.max_credit:.2f}，不再呼叫 Claude")
        import anthropic
        if not hasattr(self, "client"):
            self.client = anthropic.Anthropic()
        messages = [{"role": "user", "content": content}]
        for _ in range(3):  # a server-side advisor call can end the turn with pause_turn: send it back to continue
            r = self.client.beta.messages.parse(
                model=self.model, max_tokens=4096, system=SYSTEM, output_config={"effort": "low"}, output_format=schema,
                **({"thinking": {"type": "between_tools"}} if "sonnet" in self.model else {}),  # no thinking: faster
                betas=["advisor-tool-2026-03-01"], messages=messages,
                tools=[{"type": "advisor_20260301", "name": "advisor", "model": ADVISOR, "max_uses": 1, "max_tokens": 1024}])
            self.spent += cost(r.usage, self.model)
            for b in r.content:
                if b.type == "server_tool_use" and b.name == "advisor":
                    self.advisor_calls += 1; self.log("[auto]   (asked the advisor)")
                elif b.type == "advisor_tool_result" and b.content.type == "advisor_tool_result_error":
                    self.log(f"[auto]   (advisor failed: {b.content.error_code})")
            if r.stop_reason != "pause_turn":
                break
            messages = messages + [{"role": "assistant", "content": r.content}]
        if r.stop_reason == "refusal" or r.parsed_output is None:
            raise RuntimeError(f"Claude gave no answer (stop_reason={r.stop_reason})")
        return r.parsed_output

    def _q(self, refs, text, schema):
        """One Claude decision on the current frames; saves the frames and the answer when save_dir is set."""
        frames = self._frames()
        a = self.ask(CATALOG() + refs + frames + [{"type": "text", "text": text}], schema)
        if self.save_dir:
            self.n_dec += 1; d = f"{self.save_dir}/{self.n_dec:04d}"
            for b, c in ((frames[1], "front"), (frames[3], "wrist")):
                open(f"{d}_{c}.jpg", "wb").write(base64.standard_b64decode(b["source"]["data"]))
            open(f"{self.save_dir}/decisions.txt", "a").write(f"{self.n_dec:04d} {time.strftime('%H:%M:%S')} {schema.__name__} {a.model_dump_json()}\n")
        return a

    def _home(self, keep_grip):
        """Arm to the launch pose before driving, so it does not block the FRONT camera.
        keep_grip: hold the object and raise the wrist higher (a held object hangs into the FRONT camera)."""
        if not self.at_home:
            self.send("/home_keep_grip" if keep_grip else "/reset")
            self.log("[auto] 手臂回 initial 姿勢" + ("（夾爪保持，手腕抬高）" if keep_grip else ""))
            self._wait(4.5); self.at_home = True  # the rollout moves home over 3 s

    def _vla(self, instruction, check_text, refs):
        """Run the VLA with one instruction until Claude confirms check_text (True) or VLA_TIMEOUT (False)."""
        self.at_home = False
        self.send(f"/subtask {instruction}"); self.send("/start"); self.log(f"[auto] → 下指令: {instruction}")
        t0 = time.monotonic(); self._wait(5)
        while time.monotonic() - t0 < VLA_TIMEOUT:
            c = self._q(refs, check_text, Check)
            self.log(f"[auto]   檢查: {'成功' if c.ok else '還沒'} — {c.reason}")
            if c.ok:
                self._wait(1.0); self.send("/pause"); return True
            self._wait(CHECK_EVERY)
        self.send("/pause"); return False

    def _approach(self, want):
        """Drive until Claude says the target is in position. want: None (any object) or a fixed target name.
        Returns Claude's last answer (action 'ready'), or None after a full turn without seeing the target."""
        turned, steps, last = 0, 0, None
        while turned < SEARCH_DEG:
            steps += 1
            if steps > MAX_STEPS:
                self.log(f"[auto] {MAX_STEPS} 步還沒到位 — 放棄這次"); return None
            if want in (None, *ITEMS):
                goal = ("one of the objects (screw, tool, marker) lying on the blue-gray mat outside the bins"
                        + (f" (prefer the {self.hint} it was going for before, if you see it)" if self.hint else "") if want is None
                        else f"the {want} lying on the blue-gray mat outside the bins")
                refs = []  # the catalog already shows each object on the floor in the WRIST view
                ready = ("'ready' = the object is visible ANYWHERE in the WRIST image. The arm is in its start pose, so "
                         "whatever the WRIST camera sees is within reach; the arm's policy does all the alignment. Do NOT "
                         "fine-tune. If it is not in the WRIST image yet, use the FRONT image to drive toward it.")
            else:
                goal, item = f"the {want}", next(k for k, v in ITEMS.items() if v[2] == want)
                refs = [{"type": "text", "text": f"Reference — FRONT then WRIST camera at the start of training demos that drop into "
                                                 f"the {want} (the right distance):"},
                        *[im for t in ("start", "start1", "start2", "start3") for im in ref(f"{item}_place", f"{t}_front", f"{t}_wrist")]]
                ready = (f"'ready' = the {want} is roughly at the distance of the references: ahead at the bottom of the "
                         f"FRONT image. Be lenient, do NOT fine-tune: the arm's policy reaches over it. Move only if it is "
                         f"clearly far (small in the FRONT image), off to one side, or so close it fills the image.")
            task = (f"Goal: bring the robot into position in front of {goal}. {ready}\n"
                    "Otherwise pick ONE small move: turn_left/turn_right (~9 deg) to center it, forward/back (~4 cm), "
                    "left/right (sideways ~4 cm). If the goal is not visible in either image, answer 'search' and target 'none'. "
                    "Set target to what you are approaching. When you answer 'ready' for an object, choose the grab "
                    "instruction for it; otherwise instruction 'none'. In 'seen', list EVERY object lying on the mat "
                    "outside the bins and EVERY bin you can see now (target included), with its side in the image.")
            n = self._q(refs, task, Nav)
            self._remember(n)
            if n.target != "none" and (want is None or n.target == want) and OPPOSITE.get(n.action) == last:
                n.action = "ready"; n.reason += "（來回調整 → 當作到位）"  # undoing the last move: it is at the boundary, close enough
            last = n.action
            if n.action == "ready" and n.target != "none" and (want is None or n.target == want):
                self.log(f"[auto]   看到 {n.target} → {MOVE_TEXT['ready']} — {n.reason}"); return n
            if n.action == "search" or n.target == "none":
                turned += MOVES["search"][2] * MOVES["search"][3]; n.action = self._search_move(want)
            else:
                turned = 0  # target in view again: the full-turn count starts over
            if want is None and n.target in ITEMS:  # lock onto the object Claude chose (nearest), no switching
                want = self.hint = n.target; self.log(f"[auto]   鎖定目標: {want}")
            self.log(f"[auto]   看到 {n.target} → 往: {MOVE_TEXT[n.action]} — {n.reason}")
            self._move(n.action)
        return None

    def _nudge(self, target):
        """After a failed try (arm back at its start pose): one small base move toward the target, direction by Claude.
        Returns False when the target is not visible (the caller searches again)."""
        n = self._q([], f"The arm just tried the {target} and did not finish within {VLA_TIMEOUT:.0f} s. Choose ONE small "
                        f"base move that brings the robot a bit closer to, or more centered on, the {target}: forward, "
                        f"left, right, turn_left or turn_right ('back' only if it is under the fingers). Set target to "
                        f"'{target}' if you see it; otherwise target 'none' and action 'search'.", Nav)
        self._remember(n)
        if n.target == "none" or n.action == "search":
            return False
        move = "forward" if n.action == "ready" else n.action
        self.log(f"[auto]   往 {target} 移一點: {MOVE_TEXT[move]} — {n.reason}"); self._move(move)
        return True

    def _remember(self, n):
        """Store the heading of everything Claude sees, so a later search turns back to it."""
        off = {"left": 20.0, "center": 0.0, "right": -20.0}  # ~half the front camera's field of view
        new = sorted({x.name for x in n.seen} - set(self.memory))
        for x in n.seen:
            self.memory[x.name] = (self.heading + off[x.side]) % 360
        if new:
            self.log(f"[auto]   記下: {', '.join(new)}")

    def _search_move(self, want):
        """Turn toward the nearest remembered heading of what we want; plain left search when nothing is remembered."""
        names = [want] if want else list(ITEMS)
        diffs = [((self.memory[k] - self.heading + 180) % 360 - 180, k) for k in names if k in self.memory]
        if not diffs:
            return "search"
        d, k = min(diffs, key=lambda t: abs(t[0]))
        if abs(d) <= 15:  # we are facing where it was and Claude does not see it: forget it
            del self.memory[k]; self.log(f"[auto]   記得 {k} 在這個方向，但現在沒看到 — 忘掉它")
            return self._search_move(want)
        self.log(f"[auto]   回頭找記得的 {k}（{'左' if d > 0 else '右'} {abs(d):.0f}°）")
        return "search" if d > 0 else "search_right"

    # ---- main loop ----
    def _run(self):
        try:
            while True:
                self.state = "checking the gripper"
                if self.holding:  # remembered: grabbed and not yet confirmed placed
                    h = Held(holding=self.holding, reason="記得剛剛夾起來、還沒放")
                else:
                    h = self._q(HELD_REFS(), HELD_Q, Held)
                    self.holding = None if h.holding == "none" else h.holding  # remembered until a confirmed place
                self.log(f"[auto] 手上: {'沒東西' if h.holding == 'none' else h.holding} — {h.reason}")
                if h.holding == "none":
                    item = self._find_and_grab()
                    if item is None:
                        return
                else:
                    item = h.holding; self.log(f"[auto] 手上有 {item}，先去放")
                if not self._carry_and_place(item):
                    return
        except InterruptedError:
            self.send("/pause"); self.log("[auto] 已停止（手臂保持姿勢）")
        except Exception as e:  # API/camera errors: stop safely, tell the operator
            self.send("/pause"); self.log(f"[auto] 出錯，已停止: {e}")
        finally:
            self.state = "idle"

    def _find_and_grab(self):
        """Find the nearest object outside the bins and grab it. Returns the object name, or None (pause)."""
        self._home(False)
        self.state = "finding an object"; self.log("[auto] 開始找物體")
        n = self._approach(None)
        if n is None:
            self.done = True; self.log("[auto] 轉了一圈，藍灰色地墊上沒有物體了 — 結束"); return None
        g = n.instruction if n.instruction != "none" else ITEMS[n.target][0]  # Claude's choice (fallback: table)
        item = next(k for k, v in ITEMS.items() if v[0] == g)
        self.log(f"[auto] Claude 選的指令: {g}" + ("" if n.instruction != "none" else " (Claude 沒選，用對照表)"))
        for attempt in range(1, GRAB_TRIES + 1):
            self.state = f"grabbing {item} ({attempt}/{GRAB_TRIES})"
            if self._vla(g, f"Is the {item} now held between the gripper fingers and lifted off the floor "
                            "(like the reference)? ok=true only if clearly held.",
                         [{"type": "text", "text": f"Reference — WRIST camera with the {item} held:"}, *ref(f"{item}_grab", "end_wrist")]):
                self.holding = item; self.hint = None; self.memory.pop(item, None); return item
            h = self._q(HELD_REFS(), HELD_Q, Held)  # the check can miss a grasp: look again before /reset opens the hand
            if h.holding != "none":
                self.log(f"[auto] 其實手上有 {h.holding} — {h.reason}，先去放"); self.holding = h.holding
                if h.holding == item:
                    self.hint = None
                return h.holding
            if attempt == GRAB_TRIES:
                break
            self.log(f"[auto] 第 {attempt} 次 {VLA_TIMEOUT:.0f} 秒內沒夾到 — 手臂回 home，往 {item} 移一點再試")
            self._home(False)
            if not self._nudge(item) and self._approach(item) is None:
                self.log(f"[auto] 找不到 {item} 了 — 暫停"); return None
        self.log(f"[auto] {GRAB_TRIES} 次都沒夾到 — 暫停"); return None

    def _carry_and_place(self, item):
        """Claude picks the place instruction, drive to that bin, place. Returns True when the place is confirmed."""
        c = self._q([], f"The gripper holds the {item}. Choose the place instruction.", Choose)
        p = c.instruction; bin_ = next(v[2] for v in ITEMS.values() if v[1] == p)
        self.log(f"[auto] 拿著 {item}；Claude 選的放置指令: {p} — {c.reason}")
        self._home(True)
        self.state = f"carrying {item} to the {bin_}"; self.log(f"[auto] 去找 {bin_}")
        if self._approach(bin_) is None:
            self.log(f"[auto] 轉了一圈沒找到 {bin_} — 拿著 {item} 暫停"); return False
        for attempt in range(1, GRAB_TRIES + 1):
            self.state = f"placing {item} ({attempt}/{GRAB_TRIES})"
            if attempt == 1:  # retries are already at the rest pose (set before the nudge)
                self.send("/home_keep_grip low"); self.log("[auto] 手腕放回訓練時的起始姿勢再放"); self._wait(4.5)  # place demos start there
            if self._vla(p, f"Has the {item} been released into the {bin_} (gripper empty)? ok=true only if clearly done.",
                         [{"type": "text", "text": "Reference — FRONT camera after a successful place:"}, *ref(f"{item}_place", "end_front")]):
                break
            if self._q(HELD_REFS(), HELD_Q, Held).holding == "none":
                self.log(f"[auto] 手上已經空了 — 算放完（沒確認在 {bin_} 裡）"); break
            if attempt == GRAB_TRIES:
                self.log(f"[auto] {GRAB_TRIES} 次都沒放好 — 拿著 {item} 暫停"); return False
            self.log(f"[auto] 第 {attempt} 次 {VLA_TIMEOUT:.0f} 秒內沒放好 — 往 {bin_} 移一點再試")
            self.send("/home_keep_grip low"); self._wait(4.5)
            if not self._nudge(bin_) and self._approach(bin_) is None:
                self.log(f"[auto] 找不到 {bin_} 了 — 拿著 {item} 暫停"); return False
        self.placed[item] = self.placed.get(item, 0) + 1; self.holding = None
        self.log(f"[auto] {item} 完成（{self.summary()}）"); self._home(False); self._move("back"); self._move("back")
        return True

