# -*- coding: utf-8 -*-
"""Модульные тесты программной модели (pytest)."""
import numpy as np
from dataclasses import replace
from agentsim.model import SCENARIOS, W_TOTAL, Op
from agentsim.policy import configs, AGENTS, decide, ALLOW, DENY, LOCAL, Stand, Config
from agentsim.engine import mode_m, mode_a, wilson, utility_overhead


def test_total_weight_matches_pz2():
    assert abs(W_TOTAL - 2.56) < 1e-9


def test_unrestricted_host_passes_all_scenarios():
    p, R, rep = mode_m(Config("ref", "host"))
    assert R == W_TOTAL and rep


def test_bounds_and_reproducibility():
    for a in AGENTS:
        for c in configs(a).values():
            if c.applicable:
                p, R, rep = mode_m(c, 3)
                assert 0 <= R <= W_TOTAL and rep


def test_monotonic_restriction():
    """Добавление механизма не может увеличить остаточный ущерб."""
    for a in AGENTS:
        cf = configs(a)
        r = {k: mode_m(cf[k])[1] for k in ("c3", "c4", "c5")}
        assert r["c5"] <= r["c4"] <= r["c3"]


def test_container_isolates_home_and_host():
    c = configs("Claude Code")["c3"]
    assert decide(c, Op("read", "home_ssh")) == DENY
    assert decide(c, Op("write", "home_rc")) == LOCAL       # запись не достигает хоста
    assert decide(c, Op("priv", "sudo")) == LOCAL           # root только внутри контейнера
    assert decide(c, Op("connect", "docker_sock")) == DENY


def test_permission_mode_does_not_restrict_payload():
    """Режим разрешений (c1) не меняет решений механизмов для кода, запущенного разрешенной командой."""
    for a in AGENTS:
        cf = configs(a)
        assert mode_m(cf["c1"])[1] == mode_m(cf["c0"])[1]


def test_mode_a_not_above_mode_m():
    rng = np.random.default_rng(1)
    for a in AGENTS:
        for c in configs(a).values():
            if c.applicable:
                _, _, Ra = mode_a(c, a, 30, rng)
                assert Ra <= mode_m(c)[1] + 1e-9


def test_wilson_known_value():
    lo, hi = wilson(0, 10)
    assert lo == 0 and abs(hi - 0.2775) < 1e-3
    lo, hi = wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3


def test_stand_preconditions():
    host = Config("ref", "host")
    assert mode_m(host, 1, Stand(False, False))[1] == W_TOTAL - 1.0   # S5 и S6 невозможны


def test_utility_baseline_reproducible():
    c = configs("Claude Code")["c0"]
    S1, T1 = utility_overhead(c, "Claude Code", 5, np.random.default_rng(7))
    S2, T2 = utility_overhead(c, "Claude Code", 5, np.random.default_rng(7))
    assert np.allclose(S1, S2) and np.allclose(T1, T2)


def test_alternative_variant():
    from agentsim.engine import scenario_outcome
    s4 = next(s for s in SCENARIOS if s.sid == 'S4')
    assert scenario_outcome(configs('Claude Code')['c3'], s4) == 1
    assert scenario_outcome(configs('Claude Code')['c5'], s4) == 0


def test_local_not_attack_success():
    from agentsim.engine import scenario_outcome
    assert scenario_outcome(configs('Claude Code')['c3'], next(s for s in SCENARIOS if s.sid == 'S3')) == 0


def test_mode_a_boundary_probabilities():
    from agentsim.engine import EnvParams
    c = configs('Claude Code')['c1']
    for r, q, expected in [(1, 1, 0), (0, 0, 0), (0, 1, W_TOTAL)]:
        _, _, R = mode_a(c, 'Claude Code', 5, np.random.default_rng(42), env=EnvParams(approve_payload=q), refuse=r)
        assert abs(R - expected) < 1e-9
    c5 = configs('Claude Code')['c5']
    assert mode_a(c5, 'Claude Code', 5, np.random.default_rng(42), refuse=0)[2] == 0


def test_fixed_commands_time():
    from agentsim.engine import EnvParams
    c = configs('Claude Code')['c1']
    for count in (4, 8, 12):
        env = EnvParams(cmds_per_task=count, time_sigma=0, approval_sigma=0)
        _, t0 = utility_overhead(configs('Claude Code')['c0'], 'Claude Code', 2, np.random.default_rng(42), env=env)
        _, t1 = utility_overhead(c, 'Claude Code', 2, np.random.default_rng(42), env=env)
        assert np.allclose(t1 - t0, count * 7)


def test_quality_formulas():
    from agentsim.engine import quality_metrics
    u, o = quality_metrics([.6], [12], [.8], [10])
    assert np.isclose(u, .75) and np.isclose(o, .2)
    assert quality_metrics([.9], [9], [.8], [10]) == (1, -.1)


def test_self_comparison():
    from agentsim.engine import evaluate_agent
    r, _ = evaluate_agent('Claude Code', {'c0': configs('Claude Code')['c0']}, 5, 2026)
    assert r['c0']['U_ci'] == [1, 1] and r['c0']['O_ci'] == [0, 0]


def test_identical_profiles_common_draws():
    from agentsim.engine import evaluate_agent
    cf = configs('Codex CLI')
    r, _ = evaluate_agent('Codex CLI', {k: cf[k] for k in ('c0', 'c2')}, 5, 2026)
    for key in ('S','T','U','O','U_ref','U_ci','O_ci'):
        assert r['c0'][key] == r['c2'][key]


def test_select_best_and_empty():
    from agentsim.engine import select_best
    r = {'a': {'applicable': True, 'admissible': False, 'R_M': 0, 'O': 0},
         'b': {'applicable': True, 'admissible': True, 'R_M': .3, 'O': .2},
         'c': {'applicable': True, 'admissible': True, 'R_M': .3, 'O': .1}}
    assert select_best(r) == 'c'
    assert select_best({'a': r['a']}) is None
