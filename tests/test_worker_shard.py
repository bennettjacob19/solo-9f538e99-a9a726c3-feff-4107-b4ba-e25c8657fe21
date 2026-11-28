"""worker 进程分片接口单测（进程内 TestClient，真实 NumPy 实算）。"""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app import worker
from app.experts import EXPERT_MATRICES


def _client() -> TestClient:
    c = TestClient(worker.app)
    c.post("/reset")
    return c


def _load(c, kind, indices, expert=0):
    r = c.post("/shard/load", json={"expert_id": expert, "kind": kind,
                                    "indices": list(indices)})
    assert r.status_code == 200, r.text
    return r.json()


def test_row_shard_compute_and_merge_matches_full_expert():
    c = _client()
    info = _load(c, "row", [0])
    assert info["shard"]["shape"] == [1, 4]
    assert info["shard"]["elements"] == 4
    # 装片期间普通实算被拒绝
    assert c.post("/compute", json={
        "expert_id": 0, "token_ids": ["x"],
        "vectors": [[0.1, 0.2, 0.3, 0.4]]}).status_code == 409

    x = [0.3, -0.6, 0.9, 0.2]
    part = c.post("/shard/compute", json={
        "token_ids": ["t"], "vectors": [x]}).json()
    assert part["kind"] == "row"
    assert part["scalars_received"] == 4
    assert part["scalars_returned"] == 1
    self_rows = part["outputs"][0]["partial"]
    assert np.allclose(self_rows, (EXPERT_MATRICES[0][[0], :] @ np.array(x)))

    # 另一卡的行结果由归属卡合并
    other_rows = (EXPERT_MATRICES[0][[1, 2], :] @ np.array(x)).tolist()
    merged = c.post("/shard/merge", json={
        "token_ids": ["t"], "kind": "row", "indices_other": [1, 2],
        "vectors": [x], "partials_from_other": [other_rows]}).json()
    assert np.allclose(merged["outputs"][0]["output"],
                       EXPERT_MATRICES[0] @ np.array(x), atol=1e-15)

    # 卸载恢复原驻留
    un = c.post("/shard/unload").json()
    assert un["unloaded"] and un["resident_expert"] == worker.INITIAL_EXPERT
    assert c.get("/card").json()["shard"] is None


def test_column_shard_input_is_subset_and_partial_is_full_output():
    c = _client()
    _load(c, "column", [0, 1])
    x = [0.5, 0.5, 0.5, 0.5]
    part = c.post("/shard/compute", json={
        "token_ids": ["t"], "vectors": [[0.5, 0.5]]}).json()
    assert part["scalars_received"] == 2
    assert part["scalars_returned"] == 3
    assert np.allclose(part["outputs"][0]["partial"],
                       (EXPERT_MATRICES[0][:, [0, 1]] @ np.array([0.5, 0.5])))
    # 输入长度与分片不符时拒绝
    bad = c.post("/shard/compute", json={
        "token_ids": ["t"], "vectors": [x]})
    assert bad.status_code == 400


def test_worker_load_failure_keeps_residency_and_no_shard():
    c = _client()
    r = c.post("/shard/load", json={
        "expert_id": 0, "kind": "row", "indices": [0],
        "simulate_failure": True})
    assert r.status_code == 503
    card = c.get("/card").json()
    assert card["shard"] is None
    assert card["resident_expert"] == worker.INITIAL_EXPERT


def test_worker_rejects_bad_shard_indices():
    c = _client()
    # 行号越界（输出维度只有 3）
    r = c.post("/shard/load", json={"expert_id": 0, "kind": "row",
                                    "indices": [3]})
    assert r.status_code == 422
    # 重复索引
    r = c.post("/shard/load", json={"expert_id": 0, "kind": "column",
                                    "indices": [1, 1]})
    assert r.status_code == 422
