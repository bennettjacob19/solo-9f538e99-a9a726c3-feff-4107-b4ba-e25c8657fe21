# 边缘 MoE 推理：换入/跨卡双限调度

在边缘场景下，两张卡（两个独立进程）各常驻一个专家，共三个内置**无偏置线性
专家**。系统在「全批换入次数」和「跨卡送算条数」双上限内，尽量给出完整
结果：优先交齐尽可能多的 token，其次让完整计算（不省算）的 token 尽可能多。

## 架构

三个独立进程，进程间只通过 HTTP 通信，无共享内存：

| 进程 | 模块 | 职责 |
|------|------|------|
| `worker-a` | `app/worker.py` | 卡 A，常驻一个专家，提供换入/成批实算 |
| `worker-b` | `app/worker.py` | 卡 B，同上 |
| `gateway` | `app/gateway.py` | 编排：校验、规划、驱动 worker、加权求和、查询 |

- 专家矩阵在 `app/experts.py` 中用固定种子生成，三进程天然一致；专家是纯
  线性映射 `y = W_e x`（无偏置）。
- 网关 `app/gateway.py` 持有全部批次状态；规划器 `app/planner.py` 是纯函数，
  无 I/O，可独立单测。
- 技术栈：FastAPI + NumPy + Pydantic + Uvicorn。

## 核心规则

### 资源与动作

- **换入（swap）**：把某专家换入某张卡（顶掉当前驻留专家），计 1 次换入额度。
- **跨卡送算（cross）**：token 的归属卡未驻留目标专家、但另一张卡驻留时，
  把该 token 送到另一张卡算；每个「token × 专家」组合计 1 条跨卡额度。
- **本地实算（local）**：专家正驻留在归属卡，零成本。
- **省算（skip）**：每个 token 至多省 1 个专家，且仅当误差界达标。

### 省算误差界

省掉专家 `e`（合成系数 `c_e`）时，输入分量满足 `|x_i| ≤ 1`，逐分量最坏误差：

```
误差上界 = |c_e| · max_j Σ_i |W_e[j, i]|
        = |c_e| · 专家矩阵最大绝对行和
```

只有该上界 `≤ token 的逐分量误差上限` 时才允许省算；超过上限就必须实算。
多个省算专家的误差界逐分量相加，作为该 token 输出的总误差界。

### 规划目标（字典序）

1. 交付尽可能多的 token；
2. 其中完整计算（无省算）的 token 尽可能多；
3. 跨卡送算条数尽可能省（边缘跨卡通信更昂贵）；
4. 换入次数尽可能省。

规划器用带记忆化的深度优先搜索（token 级 + 专家级两层递归），状态只依赖
当前位置、驻留快照和剩余额度，可安全跨前缀复用。6 个 token 规模下毫秒级返回。

### 开批与无解

- 网关先求「全交齐」方案；**双限内能交齐才开批**，否则返回 `409` 不动 worker，
  并在响应里附上能交付最多 token 的部分最优解。
- 部分模式允许整体放弃 token（标记 `unfinished`），已交付输出照常可查。

### 换入失败模拟

- 开批请求可带 `fail_swap_index`（1 起算），让第 N 次换入调用失败。
- 失败**照计一次换入额度**；两张卡驻留保持不变，已冲出的实算结果保留。
- 网关按**剩余额度只重排未交付项**：失败前已实算/已省算的专家通过
  `precomputed` / `pre_skipped` 复用，不重复送算、不重复计费。
- 重排仍无法交付的 token 标 `unfinished`，其余正常交付、立即可查。

### 按专家成批实算

执行器把规划动作以 swap 为驻留硬边界分段，同一驻留期内同 `(卡, 专家)` 的
compute 合成一批调用 worker；任何 compute 发出时该卡必然正驻留目标专家。

## 单卡装不下：整行/整列分片实算

当单个专家矩阵装不进一张卡时，可把它按**整行**或**整列**切成两个非空分片，
两张卡各装一片并**实算**，由 token 的归属卡合并。实算全程使用两卡各自的
真实权重子矩阵，不省算、不用整专家兜底。

### 资源模型

- 专家矩阵固定为 `3 × 4`（3 个输出行、4 个输入列），共 12 个权重元素。
- 行切：卡 A 持若干**完整行**、卡 B 持其余行；两侧都需要整条输入 `x`，
  各算一段输出分量，非归属卡回传自己那几行结果。
- 列切：卡 A 持若干**完整列**、卡 B 持其余列；两侧各只需要自己那几列的
  输入分量，各算一个长度为 3 的部分和，非归属卡回传整段部分和，归属卡相加。
- 两片都必须非空（真正拆成两片），且每片元素数不超过对应卡容量。
- **实际跨卡标量** = 送到非归属卡的输入标量数 + 非归属卡回传的部分结果
  标量数；行切为 `4 + 对方行数`，列切为 `对方列数 + 3`（逐 token）。
  全批合计不得超过请求里的 `scalar_limit`。
- `split="auto"` 在行切/列切中取全批跨卡标量最小者（同分优先行切），也可
  指定 `"row"` / `"column"` 只看一种切法。找不到合法切法时返回 `409`，
  **不触碰任何 worker**，两卡保持原驻留。

### 执行与恢复

1. 网关先纯函数求切法；不可行 → `409`，不动 worker；
2. 两卡各 `POST /shard/load` 装自己的分片（装片期间该卡不再驻留完整专家，
   普通 `/compute` 被拒）；可指定 `fail_card` 模拟一卡装片失败 → 立即卸载
   已装分片、两卡恢复装载前驻留，返回 `503`，**整批不开始实算**；
3. 两卡各 `POST /shard/compute`，返回真实部分结果；
4. 归属卡 `POST /shard/merge` 合并（行切按行号拼装、列切逐分量相加）；
5. 无论算完还是失败，两卡 `POST /shard/unload` 卸载分片并恢复**装载前**
   驻留（不一定是初始驻留），网关同步恢复驻留视图。

结果里返回两片形状/元素数与计划、实际跨卡标量（总量、逐 token、分卡），
以及每个 token 的输出与单卡整专家的参考输出、最大绝对误差（实测在
`1e-16` 量级）。

### 互斥与保留

`/batch/shard` 与普通 `/batch/open`、`/session` 通过网关内异步锁互斥：任一
进行中时其余请求返回 `409`，不会交错触碰 worker。分片实算**不清理**已有
普通批次状态，此前交付的 token 仍可通过 `GET /tokens/{id}` 查询；分片记录
另存于 `GET /batch/shard`，并在 `GET /batch` 的 `shard` 字段中汇总。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 网关文档（含初始驻留设置与 /batch/shard 分片实算）
open http://localhost:8000/docs
```

`docker-compose.yml` 启动三个服务：`worker-a`（初始驻留专家 0）、
`worker-b`（初始驻留专家 1）、`gateway`（映射到宿主 8000 端口）。

## 主要接口

| 方法/路径 | 说明 |
|-----------|------|
| `POST /session` | 指定两卡初始驻留专家并重置全部状态 |
| `POST /batch/plan` | 只规划不开批，返回最优方案与用量（无副作用） |
| `POST /batch/open` | 开批执行；可带 `fail_swap_index` 模拟换入失败 |
| `POST /batch/shard` | 单专家行/列切两片、两卡实算并合并；可带 `fail_card` 模拟装片失败 |
| `GET /batch/shard` | 最近一次分片实算记录（切法、分片、通信量、误差、驻留） |
| `GET /batch` | 批次状态、用量、驻留、规划/执行日志、分片汇总、所有 token 汇总 |
| `GET /tokens/{id}` | 单 token 输出、误差界、实算/省算专家 |
| `GET /health` | 健康检查 |

worker 侧另有 `POST /swap`、`POST /compute`、`POST /reset`、`GET /card`；
分片接口为 `POST /shard/load`、`POST /shard/compute`、`POST /shard/merge`、
`POST /shard/unload`。

### 请求体示例

```json
{
  "swap_limit": 2,
  "cross_limit": 0,
  "fail_swap_index": 1,
  "tokens": [
    {
      "token_id": "t1",
      "home_card": "A",
      "vector": [0.1, -0.2, 0.3, -0.4],
      "experts": [0, 2],
      "coefficients": [0.5, 0.5],
      "error_cap": 0.01
    }
  ]
}
```

校验规则：至多 6 个 token；向量维度为 4 且分量在 `[-1,1]`；两个专家必须不同；
系数与专家一一对应；`error_cap` 严格为正。

分片实算示例（两卡容量 8/8 元素、全批跨卡标量上限 50、由卡 B 装片失败）：

```bash
curl -sS -X POST http://localhost:8000/batch/shard \
  -H 'Content-Type: application/json' -d '{
  "expert_id": 0,
  "card_a_capacity": 8,
  "card_b_capacity": 8,
  "scalar_limit": 50,
  "split": "auto",
  "fail_card": "B",
  "tokens": [
    {"token_id": "q1", "home_card": "A", "vector": [0.2, -0.4, 0.6, -0.8]},
    {"token_id": "q2", "home_card": "B", "vector": [-0.1, 0.3, -0.5, 0.7]}
  ]
}'
```

省略 `fail_card` 即正常分片实算；`split` 可选 `auto` / `row` / `column`。
分片 token 只需单个专家，故不带 `experts` / `coefficients` / `error_cap`。

## 本地试跑（无 Docker）

```bash
# 依赖装到独立目录（系统 Python 受 PEP 668 限制时）
python3 -m pip install --target /tmp/pylibs -r requirements.txt

PYTHONPATH=/tmp/pylibs CARD_ID=A INITIAL_EXPERT=0 \
  python3 -m uvicorn app.worker:app --port 8011
PYTHONPATH=/tmp/pylibs CARD_ID=B INITIAL_EXPERT=1 \
  python3 -m uvicorn app.worker:app --port 8012
PYTHONPATH=/tmp/pylibs \
  WORKER_A_URL=http://127.0.0.1:8011 WORKER_B_URL=http://127.0.0.1:8012 \
  python3 -m uvicorn app.gateway:app --port 8010

PYTHONPATH=/tmp/pylibs python3 -I scripts/demo.py --base http://127.0.0.1:8010
# 只跑分片实算与装片失败演练
PYTHONPATH=/tmp/pylibs python3 -I scripts/demo.py --base http://127.0.0.1:8010 --shard-only
```

## 测试

```bash
PYTHONPATH=/tmp/pylibs python3 -m pytest tests/ -v
```

- `tests/test_planner.py`：规划器纯逻辑（换入/跨卡/省算合法性、每 token 至多
  一省、双限无解、部分交付、重排复用、6 token 性能）。
- `tests/test_gateway_integration.py`：网关 + 打桩 worker 的端到端流程，含
  无解 409、加权求和、成批、跨卡计数、换入失败后省算恢复、余额耗尽标未完成、
  已交付随时可查。
- `tests/test_shard.py`：分片规划器（行切/列切通信量、auto 选更省切法、容量与
  标量上限无解）+ 网关端到端，含行切与列切数值一致、实际通信量核账、装片失败
  中止并恢复、分片后普通开批、旧批次结果仍可查、互斥锁。
- `tests/test_worker_shard.py`：worker 装片/分片实算/合并/卸载、装片期间拒绝
  普通实算、装片失败不改驻留、非法分片索引。

## 实测结果（本地三进程 HTTP 试跑）

- 原有 17 个 pytest 用例 + 新增 22 个分片用例（共 39 个）全部通过；额外 500 组随机场景的动作流
  全部满足驻留合法性、双限不超标、每 token 至多一省、成本计数一致。
- 真实三进程 `scripts/demo.py` 验证：
  - 无解批次返回 `409`，worker 未被触碰；
  - 正常批次 3 个 token 中专家 0 的三条在同一驻留期成一批实算，加权求和数值
    与独立 NumPy 复算一致，完整计算 token 误差界为 `0`；
  - 注入第一次换入失败后：失败照计、卡 A 驻留保持专家 0，重排用剩余 1 次
    换入救回必须完整计算的 token，另外两个 token 走「本地实算 + 省算」交付，
    误差界 `0.2384`（= `|0.1| × 专家1最大绝对行和`）且不超过各自 cap；
  - 失败前已冲出的专家 0 批次在重排中只实算一次，无重复送算。
- worker 单测：模拟换入失败返回 `503`、驻留与成功换入计数不变；对非驻留
  专家送算返回 `409`。

分片实算实测（同一套真实三进程 HTTP 试跑）：

- 行切：卡 A 持 2 行、卡 B 持 1 行（形状 `[2,4]` / `[1,4]`），3 个 token 的
  跨卡标量 16 与规划值一致；输出与整专家最大绝对误差 `0.0`；
- 列切：容量收紧到 A=9、B=3 时自动选列切（形状 `[3,3]` / `[3,1]`，元素 9/3），
  3 个 token 实际跨卡 14 标量（输入 5 + 回传 9），最大绝对误差 `2.2e-16`；
- 标量上限恰好等于规划值时可算，少 1 即 `409`（原因「全批跨卡标量上限不足」），
  两卡驻留不变；
- 指定 `fail_card=B`：卡 A 已装片也会被卸载，返回 `503`，`shard_compute`
  调用数与合并次数均为 0（整批未开始实算），两卡驻留恢复为装载前；
- 在卡 A 被普通批次换到专家 2 之后分片：算完/失败后两卡都恢复为 `A=2, B=1`
  （装载前快照，而非初始驻留）；随后普通开批照常交付，分片前的 token 仍可查。

## 余项与设计取舍

- 状态保存在网关进程内存，未做持久化；`/session` 会重置批次，适合演示与单
  节点边缘部署，多副本网关需要外接状态存储。
- 双限资源的次级优先顺序取「先省跨卡、再省换入」；题目只要求双限内可行，
  若业务更看重换入代价，调整 `app/planner.py` 得分元组第 3、4 分量即可。
- 专家矩阵维度固定为 4 进 3 出（`app/experts.py` 常量），扩展维度只需改常量。
- 换入失败最多模拟一次（由 `fail_swap_index` 指定）；真实环境若需多次失败
  注入，可把该字段扩展为列表，重排循环已支持按余额反复收敛。
- 分片实算目前固定「一个专家切成两片、两卡各一片」，不做多专家并行或单片
  冗余；`auto` 只按跨卡标量最小选切法（同分优先行切），未把装片开销计入。
- 装片失败只支持模拟单卡（`fail_card`），不支持模拟计算/合并阶段失败；
  计算阶段若抛错会回滚驻留并返回 `502`，但该分支未做真实的 worker 故障注入测试。
- 分片实算记录只保留最近一次（`STATE.shard`），不按批次号留存历史。
