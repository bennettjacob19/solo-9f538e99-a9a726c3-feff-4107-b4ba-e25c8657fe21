"""Gateway / orchestrator process.

职责
====
* /docs 下指定两张卡的初始驻留专家（两个独立 worker 进程各驻留一个）；
* 接收至多 6 个 token 的批次与双限（全批换入次数、跨卡送算条数）；
* 调用纯函数规划器在双限内求最优批次方案（全交齐优先，其次完整计算优先）；
* 驱动两个 worker 执行：按专家成批实算、加权求和，逐 token 交付；
* 可模拟一次换入失败：照计次数、保留原驻留与已有结果，按剩余额度只重排
  未交付项；
* 每个妥投输出立即可查，带逐分量误差界与批次用量；无解标明未完成；
* 单卡装不下单个专家时，可把该专家按整行/整列切两片、两卡各装一片实算，
  由归属卡合并；可模拟一卡装片失败（整批不开始实算）；分片送算与普通开批、
  会话重置互斥，已有普通批次结果仍可查。
"""
from __future__ import annotations

import asyncio
import os
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException

from .experts import DIM_IN, DIM_OUT, matrix_snapshot, skip_error_bound
from .models import (
    BatchRequest,
    OpenBatchRequest,
    SessionRequest,
    ShardOpenRequest,
)
from .planner import Action, PlanResult, plan_full, plan_partial, CARD_A, CARD_B
from .shard_planner import (
    OTHER,
    original_output,
    plan_shard_split,
    shard_input_vector,
)

WORKER_URL = {
    "A": os.environ.get("WORKER_A_URL", "http://worker-a:8000"),
    "B": os.environ.get("WORKER_B_URL", "http://worker-b:8000"),
}

app = FastAPI(
    title="边缘 MoE 推理网关（换入/跨卡双限调度）",
    version="1.0.0",
    description=(
        "两个独立专家进程各驻留一个专家，三个内置无偏置线性专家。"
        "在换入次数与跨卡送算条数双限内，优先完整计算尽可能多的 token。"
    ),
)


# --------------------------------------------------------------------------- #
# 进程内批次状态
# --------------------------------------------------------------------------- #
class BatchState:
    def __init__(self) -> None:
        # 批次互斥：普通开批 / 会话重置 / 分片送算三者不得交错
        self.lock = asyncio.Lock()
        self.shard: Optional[dict] = None
        self.reset_session(0, 1)

    def reset_session(self, expert_a: int, expert_b: int) -> None:
        self.residency: dict[str, int] = {"A": expert_a, "B": expert_b}
        self.initial_residency = dict(self.residency)
        self.tokens: dict[str, dict] = {}
        self.order: list[str] = []
        self.results: dict[str, dict] = {}
        self.swap_limit = 0
        self.cross_limit = 0
        self.swaps_used = 0
        self.cross_used = 0
        self.status = "idle"          # idle / running / delivered / infeasible
        self.fail_swap_index: Optional[int] = None
        self.swap_call_count = 0
        self.failure_record: Optional[dict] = None
        self.plan_log: list[dict] = []
        self.execution_log: list[dict] = []
        self.compute_batches: list[dict] = []
        self.last_plan: Optional[PlanResult] = None
        self.replan_count = 0
        self.shard = None


STATE = BatchState()


# --------------------------------------------------------------------------- #
# Worker 客户端（测试时可 monkeypatch 本模块下的这两个函数）
# --------------------------------------------------------------------------- #
async def worker_swap(card: str, expert_id: int, simulate_failure: bool) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{WORKER_URL[card]}/swap",
            json={"expert_id": expert_id, "simulate_failure": simulate_failure},
        )
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)
    return resp.json()


async def worker_compute(card: str, expert_id: int,
                         items: list[tuple[str, list[float]]]) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{WORKER_URL[card]}/compute",
            json={
                "expert_id": expert_id,
                "token_ids": [t for t, _ in items],
                "vectors": [v for _, v in items],
            },
        )
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)
    return resp.json()


async def worker_reset(card: str) -> None:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            await client.post(f"{WORKER_URL[card]}/reset")
    except httpx.HTTPError:
        # 离线测试场景下 worker 不可用时不阻断网关状态重置
        pass


async def worker_shard_load(card: str, expert_id: int, kind: str,
                            indices: list[int], simulate_failure: bool) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{WORKER_URL[card]}/shard/load",
            json={"expert_id": expert_id, "kind": kind, "indices": indices,
                  "simulate_failure": simulate_failure},
        )
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)
    return resp.json()


async def worker_shard_compute(card: str, items: list[tuple[str, list[float]]]
                               ) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{WORKER_URL[card]}/shard/compute",
            json={
                "token_ids": [t for t, _ in items],
                "vectors": [v for _, v in items],
            },
        )
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)
    return resp.json()


async def worker_shard_merge(card: str, kind: str,
                             indices_other: list[int],
                             items: list[tuple[str, list[float], list[float]]]
                             ) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{WORKER_URL[card]}/shard/merge",
            json={
                "token_ids": [t for t, _, _ in items],
                "kind": kind,
                "indices_other": indices_other,
                "vectors": [v for _, v, _ in items],
                "partials_from_other": [p for _, _, p in items],
            },
        )
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)
    return resp.json()


async def worker_shard_unload(card: str) -> None:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            await client.post(f"{WORKER_URL[card]}/shard/unload")
    except httpx.HTTPError:
        pass


# --------------------------------------------------------------------------- #
# 规划辅助
# --------------------------------------------------------------------------- #
def _token_payloads(token_ids: Optional[list[str]] = None) -> list[dict]:
    ids = token_ids if token_ids is not None else STATE.order
    return [STATE.tokens[t] for t in ids]


def _serialise_plan(plan: PlanResult) -> dict:
    return {
        "feasible": plan.feasible,
        "full_delivery": plan.full_delivery,
        "note": plan.note,
        "swaps_used": plan.swaps_used,
        "cross_used": plan.cross_used,
        "fully_computed_tokens": plan.fully_computed,
        "delivered": plan.delivered,
        "dropped": plan.dropped,
        "skipped": [{"token_id": t, "expert_id": e} for t, e in plan.skipped],
        "actions": [a.__dict__ for a in plan.actions],
    }


def _new_record() -> dict:
    return {
        "output": [0.0] * DIM_OUT,
        "computed_experts": [],
        "skipped_experts": [],
        "skip_bounds": {},
        "status": "pending",
        "fully_computed": False,
        "error_bound": None,
        "_pending": {},
    }


def _stage_compute(token_id: str, expert_id: int) -> None:
    """登记一条待实算贡献的系数（输出由 worker 批量返回后加权）。"""
    tok = STATE.tokens[token_id]
    coef = float(tok["coefficients"][tok["experts"].index(expert_id)])
    rec = STATE.results.setdefault(token_id, _new_record())
    rec["_pending"][expert_id] = coef


def _apply_worker_output(token_id: str, expert_id: int, y: list[float]) -> None:
    rec = STATE.results[token_id]
    coef = rec["_pending"].pop(expert_id)
    rec["output"] = [o + coef * v for o, v in zip(rec["output"], y)]
    if expert_id not in rec["computed_experts"]:
        rec["computed_experts"].append(expert_id)


def _mark_skip(token_id: str, expert_id: int) -> float:
    tok = STATE.tokens[token_id]
    coef = float(tok["coefficients"][tok["experts"].index(expert_id)])
    bound = skip_error_bound(expert_id, coef)
    rec = STATE.results.setdefault(token_id, _new_record())
    if expert_id not in rec["skipped_experts"]:
        rec["skipped_experts"].append(expert_id)
        rec["skip_bounds"][expert_id] = bound
    return bound


def _try_finalise(token_id: str) -> bool:
    """两个专家都已处置（实算/省算）且无挂起实算时定稿。"""
    tok = STATE.tokens[token_id]
    rec = STATE.results.get(token_id)
    if rec is None or rec["status"] == "unfinished":
        return False
    decided = set(rec["computed_experts"]) | set(rec["skipped_experts"])
    if set(tok["experts"]) <= decided and not rec["_pending"]:
        rec["error_bound"] = sum(rec["skip_bounds"].values())
        rec["fully_computed"] = len(rec["skipped_experts"]) == 0
        rec["status"] = "delivered"
        return True
    return False


# --------------------------------------------------------------------------- #
# 执行引擎
# --------------------------------------------------------------------------- #
def _schedule(actions: list[Action], eligible: set[str]) -> list[dict]:
    """把规划动作转成执行步骤，在不改变 swap 顺序的前提下按专家成批。

    规划动作按原序执行时驻留始终正确，因此任何重排都不得让 compute 跨越
    swap。规则（单遍线性扫描）：
      * 连续的 compute 动作若属于同一 (卡,专家) 且中间没有 swap，则合成一批；
      * 遇到 swap：先冲出挂起批次，再输出 swap（硬驻留边界）；
      * drop/skip 为即时动作，输出前先冲出挂起批次。
    """
    steps: list[dict] = []
    pending: Optional[dict] = None  # {"card","expert_id","actions":[...]}

    def flush():
        nonlocal pending
        if pending is not None:
            steps.append({"type": "compute_batch",
                          "card": pending["card"],
                          "expert_id": pending["expert_id"],
                          "actions": pending["actions"]})
            pending = None

    for a in actions:
        if a.token_id not in eligible:
            continue
        if a.kind == "compute":
            if pending is not None and (
                pending["card"] == a.card
                and pending["expert_id"] == a.expert_id
            ):
                pending["actions"].append(a)
            else:
                flush()
                pending = {"card": a.card, "expert_id": a.expert_id,
                           "actions": [a]}
        else:
            flush()
            steps.append({"type": a.kind, "action": a})
    flush()
    return steps


async def _flush_compute(pending: dict) -> None:
    """pending: {(card, expert_id): [(token_id, vector), ...]} 按专家成批实算。"""
    for (card, expert_id), items in sorted(pending.items()):
        data = await worker_compute(card, expert_id, items)
        cross_items = [tid for tid, _ in items
                       if STATE.tokens[tid]["home_card"] != card]
        STATE.cross_used += len(cross_items)
        STATE.compute_batches.append({
            "card": card,
            "expert_id": expert_id,
            "token_ids": [tid for tid, _ in items],
            "batch_size": len(items),
            "cross_token_ids": cross_items,
        })
        STATE.execution_log.append({
            "event": "compute_batch", "card": card, "expert_id": expert_id,
            "batch_size": len(items), "cross_count": len(cross_items),
        })
        for row in data["outputs"]:
            _apply_worker_output(row["token_id"], expert_id, row["output"])
    pending.clear()
    for tid in list(STATE.results.keys()):
        _try_finalise(tid)


async def _run_steps(steps: list[dict], fail_enabled: bool,
                     skip_precomputed: Optional[set[tuple[str, int]]] = None
                     ) -> Optional[str]:
    """执行调度步骤；返回 'failed' 表示发生了模拟换入失败（调用方负责重排）。"""
    skip_precomputed = skip_precomputed or set()
    pending: dict[tuple[str, int], list[tuple[str, list[float]]]] = {}

    for step in steps:
        if step["type"] == "drop":
            a = step["action"]
            rec = STATE.results.setdefault(a.token_id, _new_record())
            rec["status"] = "unfinished"
            rec["output"] = None
            STATE.execution_log.append(
                {"event": "drop", "token_id": a.token_id})
            continue

        if step["type"] == "skip":
            a = step["action"]
            if (a.token_id, a.expert_id) in skip_precomputed:
                continue
            bound = _mark_skip(a.token_id, a.expert_id)
            STATE.execution_log.append({
                "event": "skip", "token_id": a.token_id,
                "expert_id": a.expert_id, "error_bound": bound,
                "cap": STATE.tokens[a.token_id]["error_cap"],
            })
            _try_finalise(a.token_id)
            continue

        if step["type"] == "swap":
            await _flush_compute(pending)
            a = step["action"]
            STATE.swap_call_count += 1
            inject = fail_enabled and STATE.swap_call_count == (
                STATE.fail_swap_index or 1
            )
            if inject:
                # 模拟一次换入失败：照计次数，驻留与已有结果保持不变
                STATE.swaps_used += 1
                STATE.failure_record = {
                    "swap_call": STATE.swap_call_count,
                    "card": a.card,
                    "expert_id": a.expert_id,
                    "resident_kept": STATE.residency[a.card],
                }
                STATE.execution_log.append({
                    "event": "swap_failed", "card": a.card,
                    "expert_id": a.expert_id,
                    "swap_used_after": STATE.swaps_used,
                })
                return "failed"
            await worker_swap(a.card, a.expert_id, False)
            STATE.swaps_used += 1
            STATE.residency[a.card] = a.expert_id
            STATE.execution_log.append({
                "event": "swap_ok", "card": a.card,
                "expert_id": a.expert_id,
                "swap_used_after": STATE.swaps_used,
            })
            continue

        if step["type"] == "compute_batch":
            for a in step["actions"]:
                if (a.token_id, a.expert_id) in skip_precomputed:
                    continue  # 失败前已实算，复用部分和
                vec = STATE.tokens[a.token_id]["vector"]
                _stage_compute(a.token_id, a.expert_id)
                pending.setdefault((step["card"], step["expert_id"]), []).append(
                    (a.token_id, vec)
                )

    await _flush_compute(pending)
    return None


async def _execute(plan: PlanResult, undelivered: list[str],
                   fail_enabled: bool) -> None:
    """按调度步骤执行初始方案；失败则转入按余额重排。"""
    eligible = set(undelivered)
    steps = _schedule(plan.actions, eligible)
    outcome = await _run_steps(steps, fail_enabled)
    if outcome == "failed":
        await _replan_after_failure(eligible)


async def _replan_after_failure(undelivered_set: set[str]) -> None:
    """换入失败后：按剩余额度只重排未交付项，已交付结果原样保留。"""
    STATE.replan_count += 1
    precomputed: dict[str, set[int]] = {}
    pre_skipped: dict[str, set[int]] = {}
    remaining: list[str] = []

    for tid in STATE.order:
        if tid not in undelivered_set:
            continue
        rec = STATE.results.get(tid)
        if rec is not None and rec["status"] == "delivered":
            continue
        if rec is not None and rec["status"] == "unfinished":
            continue
        # 失败前已部分处置（实算/省算）：复用这些专家，不重复送算、不计费；
        # 完全未碰过的 token 两个集合都为空，照常全量规划
        if rec is not None:
            computed = set(rec["computed_experts"])
            skipped = set(rec["skipped_experts"])
            if computed:
                precomputed[tid] = computed
            if skipped:
                pre_skipped[tid] = skipped
        remaining.append(tid)

    swap_left = STATE.swap_limit - STATE.swaps_used
    cross_left = STATE.cross_limit - STATE.cross_used
    plan = plan_partial(
        _token_payloads(remaining), STATE.residency, swap_left, cross_left,
        precomputed=precomputed, pre_skipped=pre_skipped,
    )
    STATE.plan_log.append(
        {"stage": "replan_after_failure", **_serialise_plan(plan)}
    )
    STATE.last_plan = plan

    if not plan.feasible:
        for tid in remaining:
            rec = STATE.results.setdefault(tid, _new_record())
            rec["status"] = "unfinished"
            rec["output"] = None
        STATE.status = "infeasible"
        return

    precomputed_pairs = {
        (tid, e) for tid, exps in precomputed.items() for e in exps
    }
    pre_skipped_pairs = {
        (tid, e) for tid, exps in pre_skipped.items() for e in exps
    }
    steps = _schedule(plan.actions, set(remaining))
    await _run_steps(steps, fail_enabled=False,
                     skip_precomputed=precomputed_pairs | pre_skipped_pairs)

    for tid in remaining:
        rec = STATE.results.get(tid, {})
        if rec.get("status") != "unfinished":
            _try_finalise(tid)

    if all(STATE.results[t]["status"] in ("delivered", "unfinished")
           for t in STATE.order):
        STATE.status = (
            "delivered"
            if all(STATE.results[t]["status"] == "delivered"
                   for t in STATE.order)
            else "infeasible"
        )


# --------------------------------------------------------------------------- #
# HTTP 接口
# --------------------------------------------------------------------------- #
@app.post("/session")
async def create_session(body: SessionRequest) -> dict:
    """指定初始驻留并重置全部状态（含两个 worker 进程）。"""
    if STATE.lock.locked():
        raise HTTPException(409, "分片送算或开批进行中，请稍后重试")
    async with STATE.lock:
        await worker_reset("A")
        await worker_reset("B")
        STATE.reset_session(body.card_a_expert, body.card_b_expert)
    return {
        "status": "ok",
        "initial_residency": STATE.initial_residency,
        "expert_matrices": matrix_snapshot(),
        "dim_in": DIM_IN,
        "dim_out": DIM_OUT,
    }


@app.post("/batch/plan")
def dry_run(body: BatchRequest) -> dict:
    """只规划不开批：返回双限内的最优方案与批次用量，不产生副作用。"""
    plan = plan_full(
        [t.model_dump() for t in body.tokens],
        STATE.initial_residency,
        body.swap_limit,
        body.cross_limit,
    )
    return _serialise_plan(plan)


@app.post("/batch/open")
async def open_batch(body: OpenBatchRequest) -> dict:
    """开批：双限内能交齐才执行；否则 409 标明未完成，不动 worker。"""
    if STATE.lock.locked():
        raise HTTPException(409, "分片送算或开批进行中，请稍后重试")
    async with STATE.lock:
        payloads = [t.model_dump() for t in body.tokens]
        plan = plan_full(payloads, STATE.initial_residency,
                         body.swap_limit, body.cross_limit)
        if not plan.feasible:
            # 同时给出部分最优解，说明最多能交付多少
            partial = plan_partial(payloads, STATE.initial_residency,
                                   body.swap_limit, body.cross_limit)
            STATE.status = "infeasible"
            STATE.last_plan = partial
            STATE.plan_log = [{"stage": "open_rejected",
                               **_serialise_plan(partial)}]
            raise HTTPException(409, detail={
                "message": "双限内无法交齐全部 token，不开批",
                "best_partial": _serialise_plan(partial),
            })

        STATE.reset_session(STATE.initial_residency["A"],
                            STATE.initial_residency["B"])
        STATE.tokens = {t.token_id: t.model_dump() for t in body.tokens}
        STATE.order = [t.token_id for t in body.tokens]
        STATE.results = {}
        STATE.swap_limit = body.swap_limit
        STATE.cross_limit = body.cross_limit
        STATE.fail_swap_index = body.fail_swap_index
        STATE.status = "running"
        STATE.plan_log = [{"stage": "initial", **_serialise_plan(plan)}]
        STATE.last_plan = plan

        # 新批次从初始驻留开始：同步重置两个 worker 进程
        await worker_reset("A")
        await worker_reset("B")
        STATE.residency = dict(STATE.initial_residency)

        await _execute(plan, list(STATE.order),
                       fail_enabled=body.fail_swap_index is not None)

        if STATE.status == "running":
            delivered = sum(
                1 for t in STATE.order
                if STATE.results.get(t, {}).get("status") == "delivered"
            )
            STATE.status = ("delivered" if delivered == len(STATE.order)
                            else "infeasible")
    return batch_status()


@app.post("/batch/shard")
async def open_shard_batch(body: ShardOpenRequest) -> dict:
    """把一个现有专家按整行/整列切两片，两卡各装一片实算，归属卡合并。

    * 容量或跨卡标量上限内找不到切法：409，不动 worker，两卡照旧；
    * 可指定 ``fail_card`` 模拟一卡装片失败：整批不开始实算，两卡恢复原驻留；
    * 与普通开批、会话重置互斥；不清理已有普通批次，结果仍可查。
    """
    if STATE.lock.locked():
        raise HTTPException(409, "分片送算或开批进行中，请稍后重试")
    async with STATE.lock:
        return await _run_shard_batch(body)


# --------------------------------------------------------------------------- #
# 单专家分片实算
# --------------------------------------------------------------------------- #
def _shard_summary() -> Optional[dict]:
    rec = STATE.shard
    if rec is None:
        return None
    return {
        "status": rec["status"],
        "expert_id": rec["expert_id"],
        "split": rec["split"],
        "kind": rec["kind"],
        "shards": rec["shards"],
        "communication": rec["communication"],
        "failed_card": rec.get("failed_card"),
        "message": rec.get("message", ""),
        "residency_before": rec.get("residency_before"),
        "residency_after": rec.get("residency_after"),
        "max_abs_error_vs_full_expert": rec.get(
            "max_abs_error_vs_full_expert"),
        "tokens": rec.get("tokens", []),
    }


async def _restore_residency(prev: dict[str, int]) -> None:
    """卸载两卡分片并把驻留恢复为装载前的快照（幂等，尽力而为）。"""
    await worker_shard_unload("A")
    await worker_shard_unload("B")
    STATE.residency = dict(prev)


def _shard_failure(record: dict, status_code: int, status: str,
                   message: str) -> None:
    record.update({"status": status, "message": message})
    raise HTTPException(status_code, detail=_shard_summary())


async def _run_shard_batch(body: ShardOpenRequest) -> dict:
    tokens = [t.model_dump() for t in body.tokens]
    prev_residency = dict(STATE.residency)
    plan = plan_shard_split(
        body.expert_id, body.card_a_capacity, body.card_b_capacity,
        body.scalar_limit, tokens, body.split,
    )
    record: dict = {
        "status": "planned",
        "expert_id": body.expert_id,
        "split": body.split,
        "kind": plan.kind,
        "shards": {
            CARD_A: plan.shard_a.as_dict() if plan.shard_a else None,
            CARD_B: plan.shard_b.as_dict() if plan.shard_b else None,
        },
        "communication": {
            "limit_scalars": body.scalar_limit,
            "planned_total_scalars": plan.total_comm,
            "planned_per_token": [c.as_dict() for c in plan.comm_per_token],
            "actual_total_scalars": 0,
            "actual_input_scalars": 0,
            "actual_result_scalars": 0,
            "actual_per_token": [],
        },
        "failed_card": None,
        "message": plan.reason,
        "residency_before": prev_residency,
        "residency_after": prev_residency,
        "max_abs_error_vs_full_expert": None,
        "tokens": [],
    }
    STATE.shard = record

    if not plan.feasible:
        # 找不到切法：不动任何 worker，两卡照旧
        record["status"] = "infeasible"
        raise HTTPException(409, detail=_shard_summary())

    assert plan.shard_a is not None and plan.shard_b is not None
    specs = {CARD_A: plan.shard_a, CARD_B: plan.shard_b}

    # 1) 装片：两卡各装自己的分片；任一失败则整批不开始实算并恢复驻留
    loaded: list[str] = []
    current: Optional[str] = None
    try:
        for card in (CARD_A, CARD_B):
            current = card
            spec = specs[card]
            simulate = body.fail_card == card
            await worker_shard_load(
                card, body.expert_id, spec.kind, list(spec.indices), simulate)
            loaded.append(card)
    except Exception as exc:  # noqa: BLE001 - 任何装片错误都要回滚
        await _restore_residency(prev_residency)
        record["residency_after"] = dict(prev_residency)
        record["failed_card"] = current
        detail = getattr(exc, "detail", str(exc))
        _shard_failure(
            record, 503, "load_failed",
            f"卡 {record['failed_card']} 装片失败，整批未开始实算：{detail}",
        )

    # 2) 两卡各自用本片权重实算
    partials: dict[str, dict] = {}
    actual = {CARD_A: {"input": 0, "result": 0, "per_token": {}},
              CARD_B: {"input": 0, "result": 0, "per_token": {}}}
    try:
        for card in (CARD_A, CARD_B):
            spec = specs[card]
            items = [(t["token_id"], shard_input_vector(spec, t["vector"]))
                     for t in tokens]
            resp = await worker_shard_compute(card, items)
            partials[card] = {row["token_id"]: row["partial"]
                              for row in resp["outputs"]}
            actual[card]["input"] += int(
                resp.get("scalars_received",
                         sum(len(v) for _, v in items)))
            actual[card]["result"] += int(
                resp.get("scalars_returned",
                         sum(len(p) for p in partials[card].values())))
            for tid, vec in items:
                actual[card]["per_token"][tid] = len(vec)

        # 3) 由归属卡合并：另一卡把部分结果送到 token 的归属卡
        merged: dict[str, list[float]] = {}
        actual_per_token: list[dict] = []
        by_home: dict[str, list[tuple[str, list[float], list[float]]]] = {
            CARD_A: [], CARD_B: []}
        for t in tokens:
            home = t["home_card"]
            other = OTHER[home]
            by_home[home].append(
                (t["token_id"], shard_input_vector(specs[home], t["vector"]),
                 partials[other][t["token_id"]])
            )
        for home, items in by_home.items():
            if not items:
                continue
            other = OTHER[home]
            resp = await worker_shard_merge(
                home, plan.kind, list(specs[other].indices), items)
            merged.update({row["token_id"]: row["output"]
                           for row in resp["outputs"]})

        # 4) 实际跨卡标量：送到非归属卡的输入 + 非归属卡回传的部分结果
        actual_input = 0
        actual_result = 0
        for t in tokens:
            home = t["home_card"]
            other = OTHER[home]
            input_scalars = actual[other]["per_token"][t["token_id"]]
            result_scalars = len(partials[other][t["token_id"]])
            total = input_scalars + result_scalars
            actual_input += input_scalars
            actual_result += result_scalars
            actual_per_token.append({
                "token_id": t["token_id"],
                "home_card": home,
                "compute_card": other,
                "input_scalars": input_scalars,
                "result_scalars": result_scalars,
                "total_scalars": total,
            })
        total_actual = actual_input + actual_result
        if total_actual > body.scalar_limit:
            raise HTTPException(
                500, f"实际跨卡标量 {total_actual} 超出规划上限")

        # 5) 数值自检：与单卡整专家结果比较
        max_err = 0.0
        token_records = []
        for t in tokens:
            ref = original_output(body.expert_id, t["vector"])
            got = merged[t["token_id"]]
            err = max(abs(a - b) for a, b in zip(ref, got))
            max_err = max(max_err, err)
            token_records.append({
                "token_id": t["token_id"],
                "home_card": t["home_card"],
                "status": "computed",
                "output": got,
                "reference_output": ref,
                "max_abs_error": err,
            })
    except Exception as exc:  # noqa: BLE001 - 回滚驻留后再报告
        record.update({
            "status": "compute_failed",
            "failed_card": None,
            "message": f"分片实算失败：{getattr(exc, 'detail', exc)}",
        })
        # finally 中会卸载分片并恢复原驻留
    finally:
        # 6) 算完或失败后立即卸载分片并恢复原驻留
        await _restore_residency(prev_residency)
        record["residency_after"] = dict(prev_residency)

    if record["status"] == "compute_failed":
        raise HTTPException(502, detail=_shard_summary())

    record["status"] = "completed"
    record["tokens"] = token_records
    record["max_abs_error_vs_full_expert"] = max_err
    record["communication"].update({
        "actual_total_scalars": total_actual,
        "actual_input_scalars": actual_input,
        "actual_result_scalars": actual_result,
        "actual_per_token": actual_per_token,
        # 分卡的实际收发标量合计（装片不算通信）
        "per_card": {
            card: {
                "input_scalars": actual[card]["input"],
                "result_scalars": actual[card]["result"],
            } for card in (CARD_A, CARD_B)
        },
    })
    record["message"] = (
        f"{plan.reason}；实际跨卡 {total_actual} 标量，"
        f"与整专家最大绝对误差 {max_err:.3e}"
    )
    return _shard_summary()


@app.get("/batch")
def batch_status() -> dict:
    return {
        "status": STATE.status,
        "initial_residency": STATE.initial_residency,
        "residency_now": STATE.residency,
        "limits": {"swap": STATE.swap_limit, "cross": STATE.cross_limit},
        "usage": {
            "swaps_used": STATE.swaps_used,
            "cross_used": STATE.cross_used,
            "swap_remaining": STATE.swap_limit - STATE.swaps_used,
            "cross_remaining": STATE.cross_limit - STATE.cross_used,
            "compute_batches": STATE.compute_batches,
            "replan_count": STATE.replan_count,
        },
        "failure": STATE.failure_record,
        "plan_log": STATE.plan_log,
        "execution_log": STATE.execution_log,
        "shard": _shard_summary(),
        "tokens": [token_status(t) for t in STATE.order],
    }


@app.get("/batch/shard")
def shard_status() -> dict:
    summary = _shard_summary()
    if summary is None:
        raise HTTPException(404, "尚无分片实算记录")
    return summary


@app.get("/tokens/{token_id}")
def token_status(token_id: str) -> dict:
    if token_id not in STATE.tokens:
        raise HTTPException(404, f"未知 token {token_id}")
    tok = STATE.tokens[token_id]
    rec = STATE.results.get(token_id)
    base = {
        "token_id": token_id,
        "home_card": tok["home_card"],
        "experts": tok["experts"],
        "coefficients": tok["coefficients"],
        "error_cap": tok["error_cap"],
    }
    if rec is None:
        return {**base, "status": "pending"}
    return {
        **base,
        "status": rec.get("status", "pending"),
        "output": rec.get("output"),
        "fully_computed": rec.get("fully_computed"),
        "computed_experts": rec.get("computed_experts", []),
        "skipped_experts": rec.get("skipped_experts", []),
        "skip_error_bounds": rec.get("skip_bounds", {}),
        "error_bound": rec.get("error_bound"),
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "residency": STATE.residency}
