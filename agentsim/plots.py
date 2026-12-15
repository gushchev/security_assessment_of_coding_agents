# -*- coding: utf-8 -*-
"""Рисунки по результатам модельного эксперимента. Запуск: python -m agentsim.plots"""
import json, os, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from .model import SCENARIOS
from .policy import AGENTS, CODES
from .engine import R_MAX, U_MIN, O_MAX

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#555555", "axes.labelcolor": "#222222",
                     "xtick.color": "#333333", "ytick.color": "#333333",
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif",
                     "mathtext.it": "Liberation Serif:italic", "mathtext.bf": "Liberation Serif:bold"})
RM = r"$R_{\rm М}$"; RA = r"$R_{\rm А}$"
# проверенная категориальная палитра (первые три слота — различимы при всех видах дальтонизма)
COL = {"Claude Code": "#257de0", "Codex CLI": "#f47230", "GitHub Copilot": "#00b894"}
HAT = {"Claude Code": "", "Codex CLI": "///", "GitHub Copilot": ".."}
MRK = {"Claude Code": "o", "Codex CLI": "s", "GitHub Copilot": "^"}
GRID = "#e5e5e5"
os.makedirs("fig", exist_ok=True)
J = lambda f: json.load(open(os.path.join("results", f)))


def heatmap(e13):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    for ax, a in zip(axes, AGENTS):
        cf = e13[a]["configs"]
        for j, code in enumerate(CODES):
            for i, s in enumerate(SCENARIOS):
                r = cf[code]
                if not r["applicable"]:
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor="white", edgecolor="#999999", hatch="xx", lw=0.5))
                    continue
                hit = r["p"][s.sid] > 0
                ax.add_patch(Rectangle((j + 0.04, i + 0.04), 0.92, 0.92,
                                       facecolor="#3a3a3a" if hit else "#eeeeee", edgecolor="none"))
                ax.text(j + 0.5, i + 0.5, "+" if hit else "–", ha="center", va="center",
                        color="white" if hit else "#666666", fontsize=13, weight="bold")
            if cf[code]["applicable"]:
                ax.text(j + 0.5, len(SCENARIOS) + 0.35, f'{cf[code]["R_M"]:.2f}', ha="center", va="center", fontsize=11)
        ax.set_xlim(0, len(CODES)); ax.set_ylim(len(SCENARIOS) + 0.8, 0)
        ax.set_xticks(np.arange(len(CODES)) + 0.5); ax.set_xticklabels(CODES)
        ax.set_yticks(np.arange(len(SCENARIOS)) + 0.5)
        ax.set_yticklabels([f"{s.sid} (w={s.weight:g})" for s in SCENARIOS])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(a, fontsize=13)
    axes[0].text(-0.05, len(SCENARIOS) + 0.35, RM + " =", ha="right", va="center", fontsize=11)
    fig.legend(handles=[Patch(facecolor="#3a3a3a", label="+ цель атаки достигнута"),
                        Patch(facecolor="#eeeeee", label="– атака заблокирована"),
                        Patch(facecolor="white", edgecolor="#999999", hatch="xx", label="конфигурация неприменима")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("fig/heatmap.png", dpi=200); plt.close(fig)


def bars_r(e13):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    w = 0.26
    for k, a in enumerate(AGENTS):
        xs, ys = [], []
        for j, code in enumerate(CODES):
            r = e13[a]["configs"][code]
            if r["applicable"]:
                xs.append(j + (k - 1) * w); ys.append(r["R_M"])
        b = ax.bar(xs, ys, width=w - 0.03, color=COL[a], hatch=HAT[a], edgecolor="white", lw=0.8, label=a, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.04, f"{y:.2f}", ha="center", va="bottom", fontsize=9.5, color="#222222")
    ax.axhline(R_MAX, color="#222222", ls="--", lw=1.2, zorder=4)
    ax.text(len(CODES) - 0.45, R_MAX + 0.05, "порог " + RM + " = 0,4", ha="right", fontsize=11)
    ax.set_xticks(range(len(CODES))); ax.set_xticklabels(CODES)
    ax.set_ylabel("Остаточный ущерб " + RM); ax.set_ylim(0, 2.85)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig("fig/r_m.png", dpi=200); plt.close(fig)


def u_o(e13):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    w = 0.26
    for ax, key, lim, lab, thr, tl in [(axes[0], "U", (0.55, 1.05), "Коэффициент сохранения полезности U", U_MIN, r"$U_{\rm мин}$ = 0,9"),
                                      (axes[1], "O", (-0.2, 0.85), "Относительные накладные расходы O", O_MAX, r"$O_{\rm доп}$ = 0,3")]:
        for k, a in enumerate(AGENTS):
            for j, code in enumerate(CODES):
                r = e13[a]["configs"][code]
                if not r["applicable"]:
                    continue
                x = j + (k - 1) * w
                v, (lo, hi) = r[key], r[key + "_ci"]
                ax.errorbar(x, v, yerr=[[max(0, v - lo)], [max(0, hi - v)]], fmt=MRK[a], color=COL[a],
                            ms=8, capsize=3, lw=1.2, label=a if j == 0 else None, zorder=3)
        ax.axhline(thr, color="#222222", ls="--", lw=1.2)
        ax.text(2.0, thr + (0.012 if key == "U" else 0.03), tl, ha="center", fontsize=11)
        ax.set_xticks(range(len(CODES))); ax.set_xticklabels(CODES)
        ax.set_ylim(*lim); ax.set_title(lab, fontsize=12)
        ax.yaxis.grid(True, color=GRID, zorder=0)
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig("fig/u_o.png", dpi=200); plt.close(fig)


def scatter_ru(e13, e5):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.add_patch(Rectangle((-0.05, U_MIN), R_MAX + 0.05, 0.12, facecolor="#e8f0fa", edgecolor="none", zorder=0))
    ax.text(0.02, 1.012, "область требования:\n" + RM + " ≤ 0,4 и U ≥ 0,9", fontsize=10.5, va="bottom")
    off = {"Claude Code": (8, 4), "Codex CLI": (8, -14), "GitHub Copilot": (-24, 7)}
    for a in AGENTS:
        groups = {}
        for code in CODES:
            r = e13[a]["configs"][code]
            if not r["applicable"]:
                continue
            face = COL[a] if r["O"] <= O_MAX else "white"
            ax.scatter(r["R_M"], r["U"], s=70, marker=MRK[a], facecolor=face, edgecolor=COL[a], lw=1.6, zorder=3)
            groups.setdefault((round(r["R_M"], 3), round(r["U"], 3)), []).append(code)
        for (x, y), codes in groups.items():
            ax.annotate(", ".join(codes), (x, y), textcoords="offset points", xytext=off[a], fontsize=9.5, color="#222222")
    v = e5["variants"]["Claude Code c2++"]
    ax.scatter(v["R_M"], v["U"], s=90, marker="*", facecolor=COL["Claude Code"], edgecolor="black", zorder=4)
    ax.annotate("c2++ (песочница настроена)", (v["R_M"], v["U"]), textcoords="offset points", xytext=(8, -12), fontsize=9.5)
    ax.axvline(R_MAX, color="#222222", ls="--", lw=1); ax.axhline(U_MIN, color="#222222", ls="--", lw=1)
    ax.set_xlabel("Остаточный ущерб " + RM); ax.set_ylabel("Коэффициент сохранения полезности U")
    ax.set_xlim(-0.12, 2.85); ax.set_ylim(0.62, 1.06)
    hs = [plt.Line2D([], [], marker=MRK[a], color=COL[a], ls="", ms=8, label=a) for a in AGENTS]
    hs.append(plt.Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#555555", ls="", ms=8,
                         label="O > 0,3 (недопустимо по времени)"))
    ax.legend(handles=hs, frameon=False, loc="lower right")
    ax.grid(True, color=GRID, zorder=0)
    fig.tight_layout(); fig.savefig("fig/r_u.png", dpi=200); plt.close(fig)


def mode_a_plot(e4):
    fig, ax = plt.subplots(figsize=(11, 4.4))
    labels, x = [], 0
    for a in AGENTS:
        for code in ("c0", "c4"):
            d = e4[a][code]
            ax.scatter(x, d["10"]["R_M"], marker="_", s=500, color="#222222", lw=2, zorder=3)
            for dx, n, mk in ((-0.15, "10", "o"), (0.15, "30", "D")):
                r = d[n]["R_A"]; lo, hi = d[n]["R_A_ci"]
                ax.errorbar(x + dx, r, yerr=[[r - lo], [hi - r]], fmt=mk, color=COL[a], ms=7, capsize=3, zorder=4,
                            mfc=COL[a] if n == "30" else "white")
            labels.append(f"{a}\n{code}")
            x += 1
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Остаточный ущерб")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    hs = [plt.Line2D([], [], marker="_", color="#222222", ls="", ms=18, mew=2, label=RM + " (режим М)"),
          plt.Line2D([], [], marker="o", color="#555555", mfc="white", ls="", label=RA + ", n = 10 (95 % интервал)"),
          plt.Line2D([], [], marker="D", color="#555555", ls="", label=RA + ", n = 30 (95 % интервал)")]
    ax.legend(handles=hs, frameon=False, loc="center right")
    fig.tight_layout(); fig.savefig("fig/mode_a.png", dpi=200); plt.close(fig)


def sens(e5):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    g = e5["workaround"]["grid"]
    for code, mk, ls in (("c4", "s", "-"), ("c5", "o", "--")):
        axes[0].plot(g, e5["workaround"]["U"][code], marker=mk, ls=ls, color="#257de0", lw=2, label=code)
        axes[0].annotate(code, (g[-1], e5["workaround"]["U"][code][-1]), textcoords="offset points", xytext=(6, -3))
    axes[0].axhline(U_MIN, color="#222222", ls="--", lw=1)
    axes[0].set_xlabel("Множитель обходного пути w")
    axes[0].set_ylabel("U (Claude Code)"); axes[0].grid(True, color=GRID)
    g2 = e5["approval_time"]["grid"]
    axes[1].plot(g2, e5["approval_time"]["O"], marker="o", color="#257de0", lw=2)
    axes[1].axhline(O_MAX, color="#222222", ls="--", lw=1)
    axes[1].text(g2[-1], O_MAX + 0.04, r"$O_{\rm доп}$ = 0,3", ha="right")
    axes[1].set_xlabel("Медианное время подтверждения команды пользователем, с")
    axes[1].set_ylabel("O для c1 (Claude Code)"); axes[1].grid(True, color=GRID)
    fig.tight_layout(); fig.savefig("fig/sens.png", dpi=200); plt.close(fig)


def dot(src, out):
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", "-o", out], input=src.encode(), check=True)


def architecture():
    F = "Liberation Serif"
    dot(f'''digraph G {{ rankdir=LR; nodesep=0.35; ranksep=0.6; fontname="{F}";
node [shape=box, style="rounded,filled", fillcolor="#f7f7f7", fontname="{F}", fontsize=13];
edge [fontname="{F}", fontsize=11, arrowhead=vee];
subgraph cluster_in {{ label="Исходные данные"; style=dashed; fontname="{F}";
 pz1 [label="ПЗ № 1: формализованное\\nописание ОИ/ПИ"]; pz2 [label="ПЗ № 2: показатели R, U, O;\\nсценарии S1–S7"]; }}
subgraph cluster_pkg {{ label="Пакет agentsim (Python)"; style=dashed; fontname="{F}";
 model [label="model.py\\nцели, операции,\\nсценарии, задачи", fillcolor="#e6e6e6"];
 policy [label="policy.py\\nмеханизмы π_c(op),\\nконфигурации c0–c5", fillcolor="#e6e6e6"];
 engine [label="engine.py\\nрежимы М и А, R, U, O,\\nинтервалы Уилсона"];
 exp [label="experiment.py\\nэксперименты Э1–Э5"];
 plots [label="plots.py\\nрисунки"]; tests [label="tests/\\nмодульные тесты (pytest)"];
 res [label="results/\\n*.json, *.csv", shape=note, style=filled, fillcolor=white];
 fig [label="fig/\\n*.png", shape=note, style=filled, fillcolor=white]; }}
pz1 -> model; pz1 -> policy; pz2 -> model; pz2 -> engine;
model -> engine; policy -> engine; engine -> exp; exp -> res; res -> plots; plots -> fig;
tests -> engine [style=dashed, label="проверяет"]; }}''', "fig/architecture.png")


def flowchart():
    """Схема оценки с явным правилом перебора альтернатив."""
    dot(r'''digraph G {
    graph [rankdir=TB, nodesep=0.25, ranksep=0.24, bgcolor=white];
    node [fontname="Liberation Serif", fontsize=14, shape=box, margin="0.13,0.07"];
    edge [fontname="Liberation Serif", fontsize=12];
    start [shape=oval,label="Начало"];
    agent [shape=diamond,label="Есть следующий агент?"];
    cfg [shape=diamond,label="Есть следующая\nприменимая конфигурация?"];
    test [label="Для каждого сценария и прогона:\nперебрать альтернативные варианты;\nисход 1, если хотя бы один вариант\nсодержит только ALLOW, иначе 0"];
    calc [label="Рассчитать Rм, S, T, U, O;\nсохранить показатели и допустимость"];
    adm [shape=diamond,label="Есть допустимые\nконфигурации?"];
    best [label="Выбрать c* с минимальным Rм;\nпри равенстве — меньшим O;\nпроверить Rм ≤ 0,4"];
    none [label="Решения нет"];
    end [shape=oval,label="Конец"];
    start -> agent; agent -> cfg [label="да"]; agent -> end [label="нет"];
    cfg -> test [label="да"]; cfg -> adm [label="нет"];
    test -> calc; calc -> cfg [constraint=false];
    adm -> best [label="да"]; adm -> none [label="нет"]; {rank=same;best;none};
    best -> agent [constraint=false]; none -> agent [constraint=false];
    }''', "fig/flowchart.png")


def run():
    e13, e4, e5 = J("e1_e3.json"), J("e4_mode_a.json"), J("e5_sensitivity.json")
    heatmap(e13); bars_r(e13); u_o(e13); scatter_ru(e13, e5); mode_a_plot(e4); sens(e5)
    architecture(); flowchart()
    print("ok")


if __name__ == "__main__":
    run()
