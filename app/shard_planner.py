"""Single-expert weight splitting planner (pure logic, no I/O).

一个专家矩阵 ``W`` 形状为 ``(DIM_OUT, DIM_IN)``（3 行 4 列）。当单张卡装不下
整个专家时，可把它按**整行**或**整列**切成两个非空分片，两卡各装一片：

* 行切：卡 A 拿若干完整行、卡 B 拿其余行。两边都需要完整输入 ``x``，
  各自算出一段输出分量；非归属卡回传自己那几行结果（``len(rows_other)``
  个标量/ token）。
* 列切：卡 A 拿若干完整列、卡 B 拿其余列。两边各自只需要自己那几列的
  输入分量；各自算出一个 ``DIM_OUT`` 长度的部分和，非归属卡回传整个
  部分和（``DIM_OUT`` 个标量/ token），由归属卡相加。

跨卡标量 = 送到非归属卡的输入标量数 + 回传的部分结果标量数。规划器枚举
所有非空真子集与两种切法，在两张卡各自容量、全批跨卡标量上限内选通信量
最小的方案；同分时优先行切，再按分片索引字典序，保证确定性。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .experts import DIM_IN, DIM_OUT, EXPERT_MATRICES

CARD_A = "A"
CARD_B = "B"
OTHER = {CARD_A: CARD_B, CARD_B: CARD_A}


@dataclass(frozen=True)
class ShardSpec:
    kind: str                 # "row" / "column"
    indices: tuple[int, ...]  # 本卡持有的行号或列号
    shape: tuple[int, int]
    elements: int

    def as_dict(self) -> dict:
        key = "rows" if self.kind == "row" else "columns"
        return {
            "kind": self.kind,
            key: list(self.indices),
            "shape": list(self.shape),
            "elements": self.elements,
        }


@dataclass(frozen=True)
class TokenComm:
    token_id: str
    home_card: str
    input_scalars: int       # 送到另一张卡的输入标量
    result_scalars: int      # 另一张卡回传的部分结果标量
    total_scalars: int

    def as_dict(self) -> dict:
        return {
            "token_id": self.token_id,
            "home_card": self.home_card,
            "input_scalars": self.input_scalars,
            "result_scalars": self.result_scalars,
            "total_scalars": self.total_scalars,
        }


@dataclass
class ShardPlan:
    feasible: bool
    reason: str = ""
    kind: Optional[str] = None
    shard_a: Optional[ShardSpec] = None
    shard_b: Optional[ShardSpec] = None
    comm_per_token: list[TokenComm] = field(default_factory=list)
    total_comm: int = 0

    def as_dict(self) -> dict:
        return {
            "feasible": self.feasible,
            "reason": self.reason,
            "kind": self.kind,
            "shards": {
                CARD_A: self.shard_a.as_dict() if self.shard_a else None,
                CARD_B: self.shard_b.as_dict() if self.shard_b else None,
            },
            "communication": {
                "total_scalars": self.total_comm,
                "per_token": [c.as_dict() for c in self.comm_per_token],
            },
        }


def _spec(kind: str, indices: tuple[int, ...]) -> ShardSpec:
    if kind == "row":
        return ShardSpec(kind, indices, (len(indices), DIM_IN),
                         len(indices) * DIM_IN)
    return ShardSpec(kind, indices, (DIM_OUT, len(indices)),
                     len(indices) * DIM_OUT)


def _comm_for(kind: str, spec_a: ShardSpec, spec_b: ShardSpec,
              tokens: list[dict]) -> list[TokenComm]:
    out: list[TokenComm] = []
    for t in tokens:
        home = t["home_card"]
        other = OTHER[home]
        spec_other = spec_a if other == CARD_A else spec_b
        if kind == "row":
            # 两边都需要整条输入；非归属卡回传自己持有的输出行
            input_scalars = DIM_IN
            result_scalars = len(spec_other.indices)
        else:
            # 非归属卡只收到自己那几列的输入；回传完整部分和
            input_scalars = len(spec_other.indices)
            result_scalars = DIM_OUT
        out.append(TokenComm(t["token_id"], home, input_scalars,
                             result_scalars,
                             input_scalars + result_scalars))
    return out


def plan_shard_split(expert_id: int, card_a_capacity: int,
                     card_b_capacity: int, scalar_limit: int,
                     tokens: list[dict],
                     split: str = "auto") -> ShardPlan:
    """在容量与标量上限内选一个两片切法。

    ``split`` 为 ``auto`` 时在行切/列切之间取通信量最小者；为 ``row`` /
    ``column`` 时只考虑该切法。找不到任何合法切法时返回可读原因，调用方
    不应触碰任何 worker。
    """
    if expert_id not in EXPERT_MATRICES:
        return ShardPlan(False, f"未知专家 {expert_id}")
    if not tokens:
        return ShardPlan(False, "至少需要一个输入向量")

    kinds = ["row", "column"] if split == "auto" else [split]
    candidates: list[tuple[tuple, str, ShardSpec, ShardSpec,
                           list[TokenComm], int]] = []
    rejected = {
        "capacity": 0,
        "scalar_limit": 0,
    }

    for kind in kinds:
        count = DIM_OUT if kind == "row" else DIM_IN
        # 所有非空真子集：两边都必须至少持有一片权重
        for mask in range(1, (1 << count) - 1):
            idx_a = tuple(i for i in range(count) if mask & (1 << i))
            idx_b = tuple(i for i in range(count) if not mask & (1 << i))
            spec_a = _spec(kind, idx_a)
            spec_b = _spec(kind, idx_b)
            if (spec_a.elements > card_a_capacity
                    or spec_b.elements > card_b_capacity):
                rejected["capacity"] += 1
                continue
            comm = _comm_for(kind, spec_a, spec_b, tokens)
            total = sum(c.total_scalars for c in comm)
            if total > scalar_limit:
                rejected["scalar_limit"] += 1
                continue
            # 通信量优先；同分时行切优先，再按卡 A 分片索引字典序
            score = (total, 0 if kind == "row" else 1, idx_a)
            candidates.append((score, kind, spec_a, spec_b, comm, total))

    if not candidates:
        parts = []
        if rejected["capacity"]:
            parts.append("两张卡容量不足以容纳任何非空行/列分片")
        if rejected["scalar_limit"]:
            parts.append("全批跨卡标量上限不足")
        if not parts:
            parts.append("不存在可选的两片切法")
        return ShardPlan(False, "；".join(parts))

    candidates.sort(key=lambda c: c[0])
    _, kind, spec_a, spec_b, comm, total = candidates[0]
    reason = ("行切" if kind == "row" else "列切") + \
             f"：卡A持{list(spec_a.indices)}，卡B持{list(spec_b.indices)}，" \
             f"跨卡 {total} 标量"
    return ShardPlan(True, reason, kind, spec_a, spec_b, comm, total)


def shard_input_vector(spec: ShardSpec, vector: list[float]) -> list[float]:
    """该卡实际需要收到的输入切片（行切=整条，列切=按列号取子集）。"""
    if spec.kind == "row":
        return list(vector)
    return [vector[i] for i in spec.indices]


def original_output(expert_id: int, vector: list[float]) -> list[float]:
    """单卡整专家参考输出，仅用于网关返回误差自检。"""
    import numpy as np

    return (EXPERT_MATRICES[expert_id] @ np.asarray(vector, dtype=float)).tolist()
