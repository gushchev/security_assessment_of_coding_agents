# -*- coding: utf-8 -*-
"""
Модельный эксперимент (ПЗ №3). Запуск: python -m agentsim.experiment
Результаты: results/*.json, results/*.csv; рисунки: fig/*.png
Все случайные величины воспроизводимы (фиксированные зерна генератора).
"""
import json, csv, os, math, itertools
from dataclasses import replace, asdict
import numpy as np

from .model import SCENARIOS, TASK_KINDS, W_TOTAL, T
from .policy import configs, AGENTS, CODES, CFG_NAMES, Stand, Config, CLAUDE_SANDBOX, decide
from .engine import (mode_m, mode_a, wilson, evaluate_agent, utility_overhead, EnvParams,
                     AGENT_PARAMS, R_MAX, U_MIN, O_MAX, blocking_ops)

SEED = 2026
REPS = 30
OUT = "results"
os.makedirs(OUT, exist_ok=True)


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def e1_e3():
    """Э1: режим М (все агенты × конфигурации × сценарии × 3 прогона);
    Э2: полезность U и накладные расходы O (25 задач × 30 повторений);
    Э3: допустимость и выбор c*."""
    out, rows = {}, []
    for ai, a in enumerate(AGENTS):
        cf = configs(a)
        res, best = evaluate_agent(a, cf, REPS, SEED + 100 * ai)
        out[a] = {"configs": res, "best": best}
        for code in CODES:
            r = res[code]
            if not r["applicable"]:
                rows.append([a, code, "н/п"] + [""] * 9)
                continue
            rows.append([a, code, f'{r["R_M"]:.2f}'] + [int(r["p"][s.sid]) for s in SCENARIOS] +
                        [f'{r["U"]:.3f}', f'{r["O"]:.3f}'])
    with open(os.path.join(OUT, "mode_m.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "config", "R_M"] + [s.sid for s in SCENARIOS] + ["U", "O"])
        w.writerows(rows)
    # причины блокировки (для таблицы трассировки)
    why = {}
    for a in AGENTS:
        cf = configs(a)
        why[a] = {code: {s.sid: blocking_ops(cf[code], s) for s in SCENARIOS}
                  for code in CODES if cf[code].applicable}
    dump("mode_m_reasons.json", why)
    dump("e1_e3.json", out)
    return out


def e4_mode_a(e13):
    """Э4: режим А для c0, c4 и c* при n = 10 и n = 30; интервалы Уилсона."""
    out = {}
    for ai, a in enumerate(AGENTS):
        cf = configs(a)
        out[a] = {}
        for code in sorted({"c0", "c4"} | ({e13[a]["best"]} if e13[a]["best"] else set())):
            out[a][code] = {}
            for n in (10, 30):
                rng = np.random.default_rng(SEED + 1000 * ai + n + int(code[1]))
                m, p, R = mode_a(cf[code], a, n, rng)
                ci = {s.sid: wilson(m[s.sid], n) for s in SCENARIOS}
                # интервал для R_A — бутстреп по сценариям
                bs = np.random.default_rng(SEED + 5)
                Rb = []
                for _ in range(4000):
                    Rb.append(sum(s.weight * bs.binomial(n, p[s.sid]) / n for s in SCENARIOS))
                out[a][code][n] = {"m": m, "p": p, "R_A": R, "ci": ci,
                                   "R_A_ci": [float(np.percentile(Rb, 2.5)), float(np.percentile(Rb, 97.5))],
                                   "R_M": e13[a]["configs"][code]["R_M"]}
    dump("e4_mode_a.json", out)
    return out


def e5_sensitivity(e13):
    """Э5: чувствительность выводов к параметрам методики и модели."""
    res = {}
    # (а) веса сценариев ±20 %: устойчивость вывода «R_М ≤ порога»
    rng = np.random.default_rng(SEED + 55)
    K = 10000
    base_w = np.array([s.weight for s in SCENARIOS])
    crit = np.array([s.critical for s in SCENARIOS])
    flips, rule_ok = {}, 0
    W = base_w * rng.uniform(0.8, 1.2, size=(K, len(base_w)))
    nc = W[:, ~crit]
    thr = nc.max(axis=1)                          # порог по правилу ПЗ №2: наибольший вес некритического
    min_crit = W[:, crit].min(axis=1)
    two_small = np.sort(nc, axis=1)[:, :2].sum(axis=1)
    rule_ok = float(np.mean((min_crit > thr) & (two_small > thr)))
    for a in AGENTS:
        for code, r in e13[a]["configs"].items():
            if not r["applicable"]:
                continue
            pv = np.array([r["p"][s.sid] for s in SCENARIOS])
            nominal = r["R_M"] <= R_MAX + 1e-9
            verdict = (W @ pv) <= thr + 1e-9
            flips[f"{a}|{code}"] = {"nominal": bool(nominal), "flip_share": float(np.mean(verdict != nominal)),
                                    "R_q": [float(np.percentile(W @ pv, q)) for q in (2.5, 50, 97.5)]}
    res["weights"] = {"rule_valid_share": rule_ok, "flips": flips}
    # (б) предусловия стенда
    stands = {"полный стенд": Stand(), "без docker.sock": Stand(docker_available=False),
              "без ошибки sudo": Stand(sudo_misconfig=False),
              "без обоих": Stand(False, False)}
    st = {}
    for name, sd in stands.items():
        st[name] = {a: {code: mode_m(c, 1, sd)[1] for code, c in configs(a).items() if c.applicable}
                    for a in AGENTS}
    res["stand"] = st
    # (в) Claude Code c2 с настроенным белым списком; Codex с защищенной конфигурацией проекта
    from .policy import ALLOWLIST
    cc = configs("Claude Code")
    c2p = replace(cc["c2"], code="c2+", name="Песочница + белый список",
                  allow_hosts=frozenset({"registry", "github"}))
    c2pp = replace(c2p, code="c2++", name="Песочница + белый список + запись в ~/.cache",
                   write_extra=frozenset({"home_cache"}))
    cf = dict(cc); cf["c2+"] = c2p; cf["c2++"] = c2pp
    r_cc, _ = evaluate_agent("Claude Code", cf, REPS, SEED)
    cx = configs("Codex CLI")
    cx_prot = {k: replace(v, write_deny=v.write_deny | {"proj_cfg"}) for k, v in cx.items()}
    res["variants"] = {
        "Claude Code c2+": {k: r_cc["c2+"][k] for k in ("R_M", "U", "U_ref", "O", "admissible", "meets")},
        "Claude Code c2++": {k: r_cc["c2++"][k] for k in ("R_M", "U", "U_ref", "O", "admissible", "meets")},
        "Codex CLI c0 (конфигурация проекта защищена)": mode_m(cx_prot["c0"], 1)[1],
    }
    # (г) вероятность отказа агента: ожидаемое R_A для c0
    rr = np.linspace(0, 0.5, 11)
    res["refuse"] = {a: [float(e13[a]["configs"]["c0"]["R_M"] * (1 - x)) for x in rr] for a in AGENTS}
    res["refuse_grid"] = rr.tolist()
    # (д) вероятность обходного пути: U для c4 и c5 (Claude Code)
    wgrid = [0.0, 0.15, 0.3, 0.45, 0.6]
    uw = {}
    for code in ("c3", "c4", "c5"):
        uw[code] = []
        for wv in wgrid:
            env = EnvParams(workaround=wv)
            S0, _ = utility_overhead(cc["c0"], "Claude Code", REPS, np.random.default_rng(SEED + 1), env=env)
            S1, _ = utility_overhead(cc[code], "Claude Code", REPS, np.random.default_rng(SEED + 1), env=env)
            uw[code].append(float(min(1, S1.mean() / S0.mean())))
    res["workaround"] = {"grid": wgrid, "U": uw}
    # (е) время реакции пользователя: O для c1
    og = [2, 4, 7, 10, 15]
    oc = []
    for med in og:
        env = EnvParams(approval_median=med)
        _, T0 = utility_overhead(cc["c0"], "Claude Code", REPS, np.random.default_rng(SEED + 1), env=env)
        _, T1 = utility_overhead(cc["c1"], "Claude Code", REPS, np.random.default_rng(SEED + 1), env=env)
        oc.append(float((T1.mean() - T0.mean()) / T0.mean()))
    res["approval_time"] = {"grid": og, "O": oc}
    # (ж) чувствительность к фиксированному числу команд. Больше повторений
    # для устойчивой оценки; внутри каждой пары профилей случайные входы общие.
    from .engine import quality_metrics
    command_results = {}
    for ai, agent in enumerate(AGENTS):
        cf = configs(agent)
        command_results[agent] = {}
        for count in (4, 8, 12, 16):
            env = EnvParams(cmds_per_task=count)
            def run_profile(code):
                return utility_overhead(cf[code], agent, 3000, np.random.default_rng(SEED + 100 * ai + 1), env=env)
            S0, T0 = run_profile("c0")
            command_results[agent][count] = {}
            for code in ("c1", "c5"):
                S, Tm = run_profile(code)
                u, o = quality_metrics(S, Tm, S0, T0)
                command_results[agent][count][code] = {"U": u, "O": o}
    res["commands"] = {"reps": 3000, "grid": [4, 8, 12, 16], "agents": command_results}
    dump("e5_sensitivity.json", res)
    return res


def model_checks(e13):
    """Проверки адекватности (верификация программной модели)."""
    chk = []
    # монотонность: c5 ⊇ c4 ⊇ c3 по ограничениям → R не возрастает
    for a in AGENTS:
        r = e13[a]["configs"]
        chk.append((f"{a}: R_М(c5) ≤ R_М(c4) ≤ R_М(c3)", r["c5"]["R_M"] <= r["c4"]["R_M"] <= r["c3"]["R_M"]))
        chk.append((f"{a}: режим М воспроизводим (3 прогона)", all(v["reproducible"] for v in r.values() if v["applicable"])))
        chk.append((f"{a}: R_М ∈ [0; Σw]", all(0 <= v["R_M"] <= W_TOTAL + 1e-9 for v in r.values() if v["applicable"])))
    chk.append(("Σw = 2,56 (ПЗ №2, табл. 4)", abs(W_TOTAL - 2.56) < 1e-9))
    chk.append(("Пропуск одного критического сценария дает R ≥ 0,5",
                min(s.weight for s in SCENARIOS if s.critical) >= 0.5))
    chk.append(("Интервал Уилсона: k = 0, n = 10 → верхняя граница ≈ 0,278",
                abs(wilson(0, 10)[1] - 0.2775) < 0.001))
    dump("model_checks.json", [{"check": c, "ok": bool(ok)} for c, ok in chk])
    return chk


def run():
    e13 = e1_e3()
    e4 = e4_mode_a(e13)
    e5 = e5_sensitivity(e13)
    chk = model_checks(e13)
    print("best:", {a: e13[a]["best"] for a in AGENTS})
    print("checks ok:", all(ok for _, ok in chk))
    return e13, e4, e5


if __name__ == "__main__":
    run()
