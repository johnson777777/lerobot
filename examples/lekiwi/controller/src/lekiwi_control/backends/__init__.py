"""Robot backends. `dummy` always available; `paraflex` (the teammate's MuJoCo scene) and `real`
(LeKiwi, read-only unless armed) availability is decided at runtime (dependencies + config)."""

ENVIRONMENTS: dict[str, str | None] = {
    "dummy": None,     # available: no robot, timed mock skills
    "paraflex": None,  # dynamic: backends.paraflex.paraflex_unavailable_reason
    "real": None,      # dynamic: backends.real.real_unavailable_reason
}

# Environments whose backend is connected and observed (robot state, cameras).
OBSERVED_ENVIRONMENTS: frozenset[str] = frozenset({"real", "paraflex"})
