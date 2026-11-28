"""整行/整列分片实算：规划器纯逻辑 + 网关端到端（两个打桩 worker）。

覆盖：
* 行切、列切两种切法都能实算，数值与整专家一致；
* 通信量按「送到另一卡的输入标量 + 回传部分结果标量」实际统计；
* 容量不足 / 标量上限不足时 409，两卡未被触碰、照旧；
* 模拟一卡装片失败：整批不开始实算，两卡恢复原驻留；
* 分片送算后普通开批照常可用，已有普通批次结果仍可查。
"""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import gateway
from app.experts import DIM_IN, DIM_OUT, EXPERT_MATRICES
from app.shard_planner import plan_shard_split


# --------------------------------------------------------------------------- #
# 规划器纯逻辑
# --------------------------------------------------------------------------- #
def _tokens(homes=("A", "B")):
    return [{"token_id": f"t{i}", "home_card": h,
             "vector": [0.1, -0.2, 0.3, -0.4]}
            for i, h in enumerate(homes)]


def test_row_split_comm_counts_full_input_plus_rows():
    # 行切 2+1：按列切通信应为 4+|other_rows|；行切 2+1 每 token 4+1=5
    plan = plan_shard_split(0, 8, 4, 1000, _tokens(("A",)), split="row")
    assert plan.feasible and plan.kind == "row"
    assert plan.shard_a.elements <= 8 and plan.shard_b.elements <= 4
    assert plan.total_comm == DIM_IN + len(plan.shard_b.indices)
    assert plan.comm_per_token[0].input_scalars == DIM_IN


def test_column_split_comm_counts_subset_input_plus_full_partial():
    plan = plan_shard_split(0, 20, 20, 1000, _tokens(("A",)), split="column")
    assert plan.feasible and plan.kind == "column"
    # 列切时非归属卡只收自己那几列输入，回传完整 DIM_OUT 部分和
    assert plan.comm_per_token[0].result_scalars == DIM_OUT
    assert plan.comm_per_token[0].input_scalars == len(plan.shard_b.indices)


def test_auto_prefers_cheaper_split():
    # 容量都够：行切最佳 4+1=5，列切最佳 1+3=4 -> auto 选列切
    plan = plan_shard_split(0, 12, 12, 1000, _tokens(("A",)), split="auto")
    assert plan.kind == "column"
    assert plan.total_comm == 4
    # 只允许行切时退回行切
    row = plan_shard_split(0, 12, 12, 1000, _tokens(("A",)), split="row")
    assert row.kind == "row" and row.total_comm == 5


def test_no_split_when_capacity_too_small():
    # 每张卡最多 1 个元素：任何非空完整行(4)或列(3)都装不下
    plan = plan_shard_split(0, 1, 1, 1000, _tokens(("A",)))
    assert not plan.feasible
    assert "容量" in plan.reason


def test_no_split_when_scalar_limit_too_small():
    plan = plan_shard_split(0, 100, 100, 3, _tokens(("A",)))
    assert not plan.feasible
    assert "标量" in plan.reason


def test_comm_scales_with_token_count():
    one = plan_shard_split(0, 12, 12, 1000, _tokens(("A",)), split="auto")
    two = plan_shard_split(0, 12, 12, 1000, _tokens(("A", "A")), split="auto")
    assert two.total_comm == 2 * one.total_comm


# --------------------------------------------------------------------------- #
# 端到端：打桩两个 worker（含分片接口）
# --------------------------------------------------------------------------- #
class FakeShardWorkers:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.resident = {"A": 0, "B": 1}
        self.shard = {"A": None, "B": None}
        self.shard_compute_calls = {"A": 0, "B": 0}
        self.load_calls = {"A": 0, "B": 0}
        self.merge_calls = {"A": 0, "B": 0}
        self.unload_calls = {"A": 0, "B": 0}

    # 普通接口（与 app/worker.py 行为一致）
    async def swap(self, card, expert_id, simulate_failure):
        if simulate_failure:
            raise RuntimeError("simulated swap failure")
        self.resident[card] = expert_id
        return {"card_id": card, "resident_expert": expert_id, "ok": True}

    async def compute(self, card, expert_id, items):
        assert expert_id == self.resident[card]
        outputs = [{"token_id": tid,
                    "output": (EXPERT_MATRICES[expert_id]
                               @ np.asarray(v, dtype=float)).tolist()}
                   for tid, v in items]
        return {"card_id": card, "expert_id": expert_id,
                "batch_size": len(items), "outputs": outputs}

    # 分片接口
    async def shard_load(self, card, expert_id, kind, indices,
                         simulate_failure):
        if simulate_failure:
            raise RuntimeError(f"simulated shard load failure on {card}")
        if self.shard[card] is not None:
            raise RuntimeError("already loaded")
        matrix = EXPERT_MATRICES[expert_id]
        sub = (matrix[list(indices), :] if kind == "row"
               else matrix[:, list(indices)])
        self.shard[card] = {"expert_id": expert_id, "kind": kind,
                            "indices": tuple(indices), "sub": sub.copy(),
                            "prev_resident": self.resident[card]}
        self.resident[card] = None
        self.load_calls[card] += 1
        return {"card_id": card, "loaded": True}

    async def shard_compute(self, card, items):
        shard = self.shard[card]
        assert shard is not None
        sub = shard["sub"]
        outputs = []
        for tid, vec in items:
            x = np.asarray(vec, dtype=float)
            y = sub @ x
            outputs.append({"token_id": tid, "partial": y.tolist()})
        self.shard_compute_calls[card] += 1
        return {"card_id": card, "kind": shard["kind"],
                "indices": list(shard["indices"]),
                "scalars_received": sum(len(v) for _, v in items),
                "scalars_returned": sum(len(o["partial"]) for o in outputs),
                "outputs": outputs}

    async def shard_merge(self, card, kind, indices_other, items):
        shard = self.shard[card]
        assert shard is not None and shard["kind"] == kind
        sub = shard["sub"]
        self.merge_calls[card] += 1
        merged = []
        for tid, vec, other in items:
            x = np.asarray(vec, dtype=float)
            y_self = (sub @ x).tolist()
            if kind == "row":
                out = [0.0] * DIM_OUT
                for i, v in zip(shard["indices"], y_self):
                    out[i] = v
                for i, v in zip(indices_other, other):
                    out[i] = v
            else:
                out = [a + b for a, b in zip(y_self, other)]
            merged.append({"token_id": tid, "output": out})
        return {"card_id": card, "kind": kind, "merged": len(merged),
                "outputs": merged}

    async def shard_unload(self, card):
        shard = self.shard[card]
        if shard is None:
            return {"card_id": card, "unloaded": False,
                    "resident_expert": self.resident[card]}
        self.resident[card] = shard["prev_resident"]
        self.shard[card] = None
        self.unload_calls[card] += 1
        return {"card_id": card, "unloaded": True,
                "resident_expert": self.resident[card]}


@pytest.fixture()
def client(monkeypatch):
    fake = FakeShardWorkers()
    monkeypatch.setattr(gateway, "worker_swap", fake.swap)
    monkeypatch.setattr(gateway, "worker_compute", fake.compute)
    monkeypatch.setattr(gateway, "worker_shard_load", fake.shard_load)
    monkeypatch.setattr(gateway, "worker_shard_compute", fake.shard_compute)
    monkeypatch.setattr(gateway, "worker_shard_merge", fake.shard_merge)
    monkeypatch.setattr(gateway, "worker_shard_unload", fake.shard_unload)

    async def _reset(card: str) -> None:
        fake.reset()

    monkeypatch.setattr(gateway, "worker_reset", _reset)
    c = TestClient(gateway.app)
    c.post("/session", json={"card_a_expert": 0, "card_b_expert": 1})
    c.fake = fake  # type: ignore[attr-defined]
    return c


def _shard_body(split, homes=("A", "B"), capacity=(100, 100), scalar=1000,
                fail_card=None):
    tokens = [
        {"token_id": f"s{i}", "home_card": h,
         "vector": [0.1 * (i + 1), -0.2, 0.3, -0.4]}
        for i, h in enumerate(homes)
    ]
    body = {
        "expert_id": 0,
        "card_a_capacity": capacity[0],
        "card_b_capacity": capacity[1],
        "scalar_limit": scalar,
        "split": split,
        "tokens": tokens,
    }
    if fail_card:
        body["fail_card"] = fail_card
    return body


def _reference(expert_id, vector):
    return (EXPERT_MATRICES[expert_id] @ np.asarray(vector, dtype=float)).tolist()


@pytest.mark.parametrize("split", ["row", "column"])
def test_shard_batch_values_match_full_expert(client, split):
    homes = ("A", "B", "A")
    body = _shard_body(split, homes=homes)
    resp = client.post("/batch/shard", json=body)
    assert resp.status_code == 200, resp.text
    rec = resp.json()
    assert rec["status"] == "completed"
    assert rec["kind"] == split
    assert rec["max_abs_error_vs_full_expert"] < 1e-12

    comm = rec["communication"]
    assert comm["actual_total_scalars"] == comm["planned_total_scalars"]
    assert comm["actual_total_scalars"] <= body["scalar_limit"]
    assert len(comm["actual_per_token"]) == len(homes)

    # 每个 token 的输出与整专家一致
    by_id = {t["token_id"]: t for t in rec["tokens"]}
    for i, tok in enumerate(body["tokens"]):
        got = by_id[f"s{i}"]["output"]
        np.testing.assert_allclose(
            got, _reference(0, tok["vector"]), atol=1e-12)

    # 两卡都装过片、都实算过；归属卡执行了合并
    assert client.fake.load_calls == {"A": 1, "B": 1}
    assert client.fake.shard_compute_calls == {"A": 1, "B": 1}
    assert client.fake.merge_calls["A"] == 1  # homes A 有两条
    assert client.fake.merge_calls["B"] == 1
    # 算完两卡恢复原驻留
    assert client.fake.resident == {"A": 0, "B": 1}
    assert rec["residency_after"] == {"A": 0, "B": 1}
    assert client.fake.shard == {"A": None, "B": None}


def test_shard_comm_counts_only_actual_scalars(client):
    # 行切 2+1，home 全在 A：每 token 送 B 4 个输入 + B 回传 1 个结果
    plan = plan_shard_split(0, 100, 100, 1000, _tokens(("A", "A")), "row")
    body = _shard_body("row", homes=("A", "A"), scalar=1000)
    rec = client.post("/batch/shard", json=body).json()
    per = rec["communication"]["actual_per_token"]
    assert [p["input_scalars"] for p in per] == [DIM_IN, DIM_IN]
    assert [p["result_scalars"] for p in per] == [
        len(plan.shard_b.indices)] * 2
    assert rec["communication"]["actual_total_scalars"] == plan.total_comm
    assert rec["communication"]["actual_input_scalars"] == 2 * DIM_IN
    assert rec["communication"]["per_card"]["B"]["result_scalars"] == (
        2 * len(plan.shard_b.indices))
    # per_card 是两卡各自的实算收发量（本卡输入 × token 数、本卡部分结果大小）
    assert rec["communication"]["per_card"]["A"]["input_scalars"] == 2 * DIM_IN
    assert rec["communication"]["per_card"]["A"]["result_scalars"] == (
        2 * len(plan.shard_a.indices))


def test_shard_capacity_infeasible_leaves_cards_untouched(client):
    body = _shard_body("auto", capacity=(1, 1))
    resp = client.post("/batch/shard", json=body)
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["status"] == "infeasible"
    assert "容量" in detail["message"]
    assert client.fake.load_calls == {"A": 0, "B": 0}
    assert client.fake.shard_compute_calls == {"A": 0, "B": 0}
    assert client.fake.resident == {"A": 0, "B": 1}


def test_shard_scalar_limit_infeasible_leaves_cards_untouched(client):
    body = _shard_body("auto", scalar=3)
    resp = client.post("/batch/shard", json=body)
    assert resp.status_code == 409
    assert "标量" in resp.json()["detail"]["message"]
    assert client.fake.load_calls == {"A": 0, "B": 0}


@pytest.mark.parametrize("fail_card", ["A", "B"])
def test_shard_load_failure_aborts_batch_and_restores(client, fail_card):
    other = "B" if fail_card == "A" else "A"
    body = _shard_body("row", fail_card=fail_card)
    resp = client.post("/batch/shard", json=body)
    assert resp.status_code == 503
    rec = resp.json()["detail"]
    assert rec["status"] == "load_failed"
    assert rec["failed_card"] == fail_card
    # 整批不得开始实算
    assert client.fake.shard_compute_calls == {"A": 0, "B": 0}
    assert client.fake.merge_calls == {"A": 0, "B": 0}
    # 两卡恢复原驻留；若另一卡先装上了，必须卸载
    assert client.fake.resident == {"A": 0, "B": 1}
    assert client.fake.shard == {"A": None, "B": None}
    assert rec["residency_after"] == {"A": 0, "B": 1}
    if fail_card == "B":
        assert client.fake.load_calls[other] == 1  # A 曾装上但已卸载


def test_normal_batch_still_works_after_shard_failure(client):
    bad = _shard_body("row", fail_card="B")
    assert client.post("/batch/shard", json=bad).status_code == 503

    # 失败后立刻开普通批次：应照常交付
    token = {"token_id": "n1", "home_card": "A",
             "vector": [0.1, -0.2, 0.3, -0.4],
             "experts": [0, 1], "coefficients": [0.5, 0.5],
             "error_cap": 0.01}
    resp = client.post("/batch/open",
                       json={"swap_limit": 0, "cross_limit": 1,
                             "tokens": [token]})
    assert resp.status_code == 200
    st = resp.json()
    assert st["status"] == "delivered"
    rec = client.get("/tokens/n1").json()
    np.testing.assert_allclose(
        rec["output"],
        np.asarray(_reference(0, token["vector"])) * 0.5
        + np.asarray(_reference(1, token["vector"])) * 0.5, atol=1e-12)


def test_shard_keeps_previous_normal_batch_results_queryable(client):
    token = {"token_id": "keep", "home_card": "B",
             "vector": [0.2, 0.2, -0.1, 0.4],
             "experts": [1, 0], "coefficients": [0.5, 0.5],
             "error_cap": 0.01}
    assert client.post("/batch/open",
                       json={"swap_limit": 0, "cross_limit": 1,
                             "tokens": [token]}).status_code == 200
    before = client.get("/tokens/keep").json()
    assert before["status"] == "delivered"

    body = _shard_body("column", homes=("A",))
    assert client.post("/batch/shard", json=body).status_code == 200

    after = client.get("/tokens/keep").json()
    assert after["status"] == "delivered"
    np.testing.assert_allclose(
        after["output"], before["output"], atol=0)
    # 分片记录可单独查询
    assert client.get("/batch/shard").json()["status"] == "completed"


def test_busy_lock_rejects_shard_normal_open_and_session(client):
    import asyncio

    from app import gateway

    old = gateway.STATE.lock
    lock = asyncio.Lock()
    asyncio.run(lock.acquire())  # 模拟另一次分片送算 / 开批正在进行
    gateway.STATE.lock = lock
    try:
        body = _shard_body("row", homes=("A",))
        assert client.post("/batch/shard", json=body).status_code == 409
        token = {"token_id": "m1", "home_card": "A",
                 "vector": [0.1, 0.2, 0.3, 0.4],
                 "experts": [0, 1], "coefficients": [0.5, 0.5],
                 "error_cap": 0.01}
        assert client.post("/batch/open", json={
            "swap_limit": 0, "cross_limit": 1,
            "tokens": [token]}).status_code == 409
        assert client.post("/session", json={
            "card_a_expert": 0, "card_b_expert": 1}).status_code == 409
        # 互斥期间 worker 完全未被触碰
        assert client.fake.load_calls == {"A": 0, "B": 0}
        assert client.fake.shard_compute_calls == {"A": 0, "B": 0}
    finally:
        gateway.STATE.lock = old


def test_shard_validation(client):
    body = _shard_body("row", homes=("A",))
    body["tokens"] = [
        {"token_id": "x", "home_card": "C", "vector": [0.1, 0.2, 0.3, 0.4]}]
    assert client.post("/batch/shard", json=body).status_code == 422

    body = _shard_body("row", homes=("A",))
    body["expert_id"] = 9
    assert client.post("/batch/shard", json=body).status_code == 422

    body = _shard_body("row", homes=("A",) * 7)
    assert client.post("/batch/shard", json=body).status_code == 422
