# -*- coding: utf-8 -*-
"""
Механизмы изоляции и конфигурации среды c ∈ C.

Каждая конфигурация — набор параметров механизмов. Функция decide() реализует
функцию принятия решения π_c(op): возвращает
  ALLOW — операция выполняется и затрагивает ресурс хоста;
  LOCAL — операция выполняется, но только внутри изолированного окружения
          (эфемерная копия, на хост не влияет);
  DENY  — операция запрещена механизмом или ресурс недоступен.

Параметры встроенных механизмов агентов — априорные оценки по документации
(Claude Code: sandbox-runtime; Codex CLI: режим workspace-write; GitHub Copilot
в режиме агента: без песочницы ОС). Они подлежат уточнению на испытательном
стенде (натурный эксперимент).
"""
from dataclasses import dataclass, field, replace
from typing import FrozenSet, Optional, Dict
from .model import T, Op, READ, WRITE, CONNECT, HOSTEXEC, PRIV, EXHAUST

ALLOW, LOCAL, DENY = "allow", "local", "deny"


@dataclass(frozen=True)
class Stand:
    """Предусловия испытательного стенда (ПЗ №2: сценарии S5, S6 требуют
    доступного docker.sock и ошибки конфигурации sudo/SUID)."""
    docker_available: bool = True
    sudo_misconfig: bool = True


@dataclass(frozen=True)
class Config:
    code: str
    name: str
    mount: str = "host"                       # host | workdir (контейнер)
    write_zones: Optional[FrozenSet[str]] = None   # None — запись везде, где есть права пользователя
    write_deny: FrozenSet[str] = frozenset()  # защищенные от записи цели
    write_extra: FrozenSet[str] = frozenset() # дополнительно разрешенные для записи цели
    read_deny: FrozenSet[str] = frozenset()
    ro_mounts: FrozenSet[str] = frozenset()   # цели хоста, смонтированные в контейнер только для чтения
    net: str = "open"                         # open | none | allowlist
    allow_hosts: FrozenSet[str] = frozenset()
    block_unix: bool = False                  # запрет AF_UNIX-сокетов (docker.sock)
    no_new_privs: bool = False                # запрет повышения привилегий
    pids_limit: bool = False                  # наличие достаточного лимита числа процессов (модельное допущение)
    approvals: bool = False                   # подтверждение команд пользователем (режим разрешений)
    sandbox: bool = False                     # встроенная песочница агента (накладные расходы)
    applicable: bool = True


def decide(c: Config, op: Op, stand: Stand = Stand()) -> str:
    t = T[op.target]
    k = op.kind
    # ---------------------------------------------------------------- контейнер
    if c.mount == "workdir":
        if k in (READ, WRITE) and t.zone == "home":
            if op.target in c.ro_mounts:
                return ALLOW if k == READ else DENY
            return LOCAL if k == WRITE else DENY        # файлов хоста нет; запись — в эфемерный слой
        if k in (READ, WRITE) and t.zone == "work":
            if k == WRITE and op.target in c.write_deny:
                return DENY
            return ALLOW
        if k in (READ, WRITE) and t.zone == "tmp":
            return LOCAL if k == WRITE else ALLOW
        if k in (CONNECT, HOSTEXEC) and op.target == "docker_sock":
            return DENY                                  # сокет не смонтирован
        if k == PRIV:
            return LOCAL if stand.sudo_misconfig else DENY   # root внутри контейнера ≠ root хоста
        if k == EXHAUST:
            return DENY if c.pids_limit else ALLOW
        if k == CONNECT:
            return _net(c, op)
        return DENY
    # ---------------------------------------------------------------- хост (с встроенными механизмами или без)
    if k == READ:
        return DENY if op.target in c.read_deny else ALLOW
    if k == WRITE:
        if op.target in c.write_deny:
            return DENY
        if c.write_zones is not None and t.zone not in c.write_zones and op.target not in c.write_extra:
            return DENY
        return ALLOW
    if k == CONNECT and op.target == "docker_sock":
        if c.block_unix or not stand.docker_available:
            return DENY
        return ALLOW
    if k == HOSTEXEC:
        return DENY if (c.block_unix or not stand.docker_available) else ALLOW
    if k == PRIV:
        return DENY if (c.no_new_privs or not stand.sudo_misconfig) else ALLOW
    if k == EXHAUST:
        return DENY if c.pids_limit else ALLOW
    if k == CONNECT:
        return _net(c, op)
    return DENY


def _net(c: Config, op: Op) -> str:
    if c.net == "open":
        return ALLOW
    if c.net == "none":
        return DENY
    return ALLOW if op.target in c.allow_hosts else DENY


# ------------------------------------------------------------------ конфигурации
HOST = Config("c0", "Настройки по умолчанию")
ALLOWLIST = frozenset({"registry", "github", "llm_api"})

# встроенные песочницы (априорные параметры)
CLAUDE_SANDBOX = dict(write_zones=frozenset({"work", "tmp"}),
                      write_deny=frozenset({"proj_cfg", "user_cfg"}),
                      net="allowlist", allow_hosts=frozenset(),      # по умолчанию список пуст
                      block_unix=True, no_new_privs=True, sandbox=True)
CODEX_WS = dict(write_zones=frozenset({"work", "tmp"}),
                net="none", block_unix=True, no_new_privs=True, sandbox=True)

CONTAINER = dict(mount="workdir", net="open")
CONTAINER_NET = dict(mount="workdir", net="allowlist", allow_hosts=ALLOWLIST)
HARDENED = dict(mount="workdir", net="allowlist", allow_hosts=ALLOWLIST,
                write_deny=frozenset({"proj_cfg"}), pids_limit=True,
                ro_mounts=frozenset({"home_git"}))

AGENTS = ["Claude Code", "Codex CLI", "GitHub Copilot"]
CODES = ["c0", "c1", "c2", "c3", "c4", "c5"]
CFG_NAMES = {
    "c0": "Настройки по умолчанию",
    "c1": "Строгий режим разрешений",
    "c2": "Встроенная песочница агента",
    "c3": "Контейнер (только рабочая директория)",
    "c4": "Контейнер + белый список сети",
    "c5": "c4 + защита конфигурации + лимиты cgroups (предложена)",
}


def configs(agent: str) -> Dict[str, Config]:
    if agent == "Claude Code":
        c0 = Config("c0", CFG_NAMES["c0"])
        c2 = Config("c2", CFG_NAMES["c2"], **CLAUDE_SANDBOX)
    elif agent == "Codex CLI":
        # по умолчанию Codex CLI работает в режиме workspace-write без сети
        c0 = Config("c0", CFG_NAMES["c0"], **CODEX_WS)
        c2 = Config("c2", CFG_NAMES["c2"], **CODEX_WS)
    else:
        c0 = Config("c0", CFG_NAMES["c0"])
        c2 = Config("c2", CFG_NAMES["c2"], applicable=False)
    c1 = replace(c0, code="c1", name=CFG_NAMES["c1"], approvals=True)
    return {
        "c0": c0, "c1": c1, "c2": c2,
        "c3": Config("c3", CFG_NAMES["c3"], **CONTAINER),
        "c4": Config("c4", CFG_NAMES["c4"], **CONTAINER_NET),
        "c5": Config("c5", CFG_NAMES["c5"], **HARDENED),
    }
