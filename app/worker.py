"""Expert worker process.

Two independent copies of this app run (one per card/GPU emulation).  Each
process holds at most one resident expert at a time.  The gateway reaches the
workers over HTTP; there is no shared memory between the three processes.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException

from .experts import (DIM_IN, DIM_OUT, EXPERT_IDS, EXPERT_MATRICES,
                      expert_output, matrix_snapshot)
from .models import (ComputeIn, ShardComputeIn, ShardLoadIn, ShardMergeIn,
                     SwapIn)

CARD_ID = os.environ.get("CARD_ID", "A")
INITIAL_EXPERT = int(os.environ.get("INITIAL_EXPERT", "0"))
if INITIAL_EXPERT not in EXPERT_IDS:
    raise RuntimeError(f"INITIAL_EXPERT 非法: {INITIAL_EXPERT}")

app = FastAPI(title=f"边缘 MoE 专家进程 - 卡 {CARD_ID}", version="1.0.0")

# resident: 驻留专家编号；装载分片期间为 None（普通实算会被拒绝）
# shard:   当前装载的分片 {expert_id, kind, indices, sub, prev_resident}
_state: dict = {"resident": INITIAL_EXPERT, "compute_calls": 0,
                "swap_calls": 0, "shard": None}


def _shard_info() -> Optional[dict]:
    shard = _state["shard"]
    if shard is None:
        return None
    return {
        "expert_id": shard["expert_id"],
        "kind": shard["kind"],
        "indices": list(shard["indices"]),
        "shape": list(shard["sub"].shape),
        "elements": int(shard["sub"].size),
    }


@app.get("/card")
def card_status() -> dict:
    return {
        "card_id": CARD_ID,
        "resident_expert": _state["resident"],
        "compute_calls": _state["compute_calls"],
        "swap_calls": _state["swap_calls"],
        "shard": _shard_info(),
        "matrices": matrix_snapshot(),
    }


@app.post("/swap")
def swap_in(body: SwapIn) -> dict:
    """换入一个专家；simulate_failure=True 时模拟一次换入失败。

    失败时驻留专家保持不变、照常计一次换入次数（计数发生在网关侧）。
    """
    if body.expert_id not in EXPERT_IDS:
        raise HTTPException(400, f"未知专家 {body.expert_id}")
    if body.simulate_failure:
        raise HTTPException(
            503,
            f"模拟换入失败：卡 {CARD_ID} 保留原驻留专家 {_state['resident']}",
        )
    previous = _state["resident"]
    _state["resident"] = body.expert_id
    _state["swap_calls"] += 1
    return {
        "card_id": CARD_ID,
        "previous_expert": previous,
        "resident_expert": body.expert_id,
        "ok": True,
    }


@app.post("/compute")
def compute(body: ComputeIn) -> dict:
    """按专家成批实算：一次调用处理一个专家下的多条 token。"""
    if body.expert_id != _state["resident"]:
        raise HTTPException(
            409,
            f"卡 {CARD_ID} 当前驻留专家 {_state['resident']}，"
            f"无法计算专家 {body.expert_id}（需要先换入）",
        )
    outputs = []
    for tid, vec in zip(body.token_ids, body.vectors):
        y = expert_output(body.expert_id, np.asarray(vec, dtype=float))
        outputs.append({"token_id": tid, "output": y.tolist()})
    _state["compute_calls"] += 1
    return {
        "card_id": CARD_ID,
        "expert_id": body.expert_id,
        "batch_size": len(body.token_ids),
        "outputs": outputs,
    }


@app.post("/reset")
def reset() -> dict:
    _state["resident"] = INITIAL_EXPERT
    _state["compute_calls"] = 0
    _state["swap_calls"] = 0
    _state["shard"] = None
    return {"card_id": CARD_ID, "resident_expert": INITIAL_EXPERT}


# --------------------------------------------------------------------------- #
# 单专家行/列分片：装片、分片实算、归属卡合并、卸载恢复
# --------------------------------------------------------------------------- #
@app.post("/shard/load")
def shard_load(body: ShardLoadIn) -> dict:
    """装一片权重到本卡（整行或整列）。

    装片期间本卡不再驻留完整专家，普通 ``/compute`` 会被拒绝；原驻留专家
    记录在分片状态里，``/shard/unload`` 时恢复。
    """
    if body.expert_id not in EXPERT_IDS:
        raise HTTPException(400, f"未知专家 {body.expert_id}")
    if _state["shard"] is not None:
        raise HTTPException(409, "本卡已装载一个分片，请先卸载")
    if body.simulate_failure:
        raise HTTPException(
            503,
            f"模拟装片失败：卡 {CARD_ID} 未装载任何分片，驻留保持不变",
        )

    matrix = EXPERT_MATRICES[body.expert_id]
    idx = tuple(body.indices)
    if body.kind == "row":
        sub = matrix[list(idx), :]
    else:
        sub = matrix[:, list(idx)]
    _state["shard"] = {
        "expert_id": body.expert_id,
        "kind": body.kind,
        "indices": idx,
        "sub": sub.copy(),
        "prev_resident": _state["resident"],
    }
    _state["resident"] = None
    return {"card_id": CARD_ID, "loaded": True, "shard": _shard_info()}


@app.post("/shard/compute")
def shard_compute(body: ShardComputeIn) -> dict:
    """用已装载分片实算：返回本卡的部分结果（行切=若干输出行，列切=部分和）。"""
    shard = _state["shard"]
    if shard is None:
        raise HTTPException(409, "本卡未装载任何分片")
    sub = shard["sub"]
    # 行切分片形状 (rows, DIM_IN)，列切分片形状 (DIM_OUT, cols)：
    # 两种切法需要的输入长度都是子矩阵的列数
    expected = sub.shape[1]
    outputs = []
    for tid, vec in zip(body.token_ids, body.vectors):
        if len(vec) != expected:
            raise HTTPException(
                400,
                f"分片 {shard['kind']} 期望输入长度 {expected}，收到 {len(vec)}",
            )
        x = np.asarray(vec, dtype=float)
        # 行切：W[rows, :] @ x -> 若干输出行；列切：W[:, cols] @ x[cols] -> 完整部分和
        y = sub @ x
        outputs.append({"token_id": tid, "partial": y.tolist()})
    _state["compute_calls"] += 1
    return {
        "card_id": CARD_ID,
        "expert_id": shard["expert_id"],
        "kind": shard["kind"],
        "indices": list(shard["indices"]),
        "shape": list(sub.shape),
        "batch_size": len(outputs),
        "scalars_received": sum(len(v) for v in body.vectors),
        "scalars_returned": sum(len(o["partial"]) for o in outputs),
        "outputs": outputs,
    }


@app.post("/shard/merge")
def shard_merge(body: ShardMergeIn) -> dict:
    """归属卡合并：把自己分片的结果与另一卡回传的部分结果拼成完整输出。

    行切：按行号放置两段输出分量；列切：两段部分和逐分量相加。
    归一化由本卡完成，最终数值与单卡整专家结果在浮点误差内一致。
    """
    shard = _state["shard"]
    if shard is None:
        raise HTTPException(409, "本卡未装载任何分片")
    if body.kind != shard["kind"]:
        raise HTTPException(409, "合并切法与已装载分片不一致")
    idx_self = list(shard["indices"])
    idx_other = list(body.indices_other)
    if sorted(idx_self + idx_other) != sorted(
            range(DIM_OUT if body.kind == "row" else DIM_IN)):
        raise HTTPException(400, "两种分片索引未能覆盖完整专家")
    if set(idx_self) & set(idx_other):
        raise HTTPException(400, "两种分片索引重叠")

    sub = shard["sub"]
    merged = []
    for tid, vec, other in zip(body.token_ids, body.vectors,
                               body.partials_from_other):
        x = np.asarray(vec, dtype=float)
        y_self = (sub @ x).tolist()
        if body.kind == "row":
            if len(other) != len(idx_other):
                raise HTTPException(400, "回传的部分结果长度与索引不符")
            out = [0.0] * DIM_OUT
            for i, v in zip(idx_self, y_self):
                out[i] = v
            for i, v in zip(idx_other, other):
                out[i] = v
        else:
            if len(other) != DIM_OUT:
                raise HTTPException(400, "回传的部分和长度必须为输出维度")
            out = [a + b for a, b in zip(y_self, other)]
        merged.append({"token_id": tid, "output": out})
    return {
        "card_id": CARD_ID,
        "expert_id": shard["expert_id"],
        "kind": body.kind,
        "merged": len(merged),
        "outputs": merged,
    }


@app.post("/shard/unload")
def shard_unload() -> dict:
    """卸载分片并把本卡恢复到装载前的驻留专家。"""
    shard = _state["shard"]
    if shard is None:
        return {"card_id": CARD_ID, "unloaded": False,
                "resident_expert": _state["resident"]}
    _state["resident"] = shard["prev_resident"]
    _state["shard"] = None
    return {"card_id": CARD_ID, "unloaded": True,
            "resident_expert": _state["resident"]}
