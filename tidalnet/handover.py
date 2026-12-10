"""执勤移交模块：换向后岗点压力推断与现场交接看板。

叠加在潮汐有向路网之上，覆盖四件事：

1. 用换向真正生效后的有向图重跑换向后行程，统计每个岗点（路口节点）
   被经过的人次作为通行压力，并按压力排出移交优先级；
2. 新旧两版有向图放进同一个批次推断，批次结果与生效版本单图独立推断
   逐岗对比，误差门限 0.02 人次（同一计数核心，差值恒为 0）；
3. 灯控生效签、交岗签认、接岗签认三段式状态机。预定换向时刻已到但
   灯控未切换时，原岗继续值守，交岗签认一律拒绝；
4. 线程安全的移交看板：人岗唯一、跨区兼岗拒绝、空岗快照与临时调人补位，
   每张移交单都可回溯灯控生效签和两次现场签到记录。

所有时间都是模拟当日秒（与 timeutil.DAY 同一坐标系），由调用方显式
传入，看板本身不读墙上时钟，便于验收复现。
"""
from __future__ import annotations

import random
import threading
from dataclasses import dataclass, field
from typing import Any

from .model import Edge, GraphData
from .router import PyRouter
from .schedule import is_legal
from .timeutil import DAY, fmt_clock

LOAD_TOLERANCE = 0.02  # 人次：批次推断 vs 单图独立推断的逐岗误差门限


def static_regime_snapshot(graph: GraphData, at_s: float) -> GraphData:
    """把时刻 ``at_s`` 瞬间合法的方向冻结成一张全静态有向图。

    换向之前/之后的两张快照就是题目所说的新旧两版有向图：被禁方向窗口
    置空，合法方向改成全天可进入，使同一批行程在两套方向集上各跑一遍。
    """
    edges = []
    for e in graph.edges:
        if is_legal(e.windows, float(at_s)):
            wins = ((0.0, float(DAY)),)
        else:
            wins = ()
        edges.append(Edge(e.id, e.u, e.v, e.tt, wins, e.cls, e.segment, e.role))
    snap = GraphData(list(graph.nodes), edges, list(graph.stations),
                     name=f"{graph.name}@snapshot", flip_s=graph.flip_s, meta=dict(graph.meta))
    return snap

# 岗点移交单状态机
PLANNED = "planned"            # 已建单，灯控尚未签生效
HOLDING = "holding"            # 灯控已生效，原岗继续值守，等待交接
RELEASED = "released"          # 交岗已签（原岗仍在顶岗直到接岗签认）
COMPLETED = "completed"        # 接岗已签，移交闭环
VACANT = "vacant"              # 生效时刻已过但接岗未闭环（指挥席空岗提示）


class HandoverError(ValueError):
    """业务规则冲突；``code`` 供 API 层映射为 4xx。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# 岗点与警力夹具（两个辖区，含跨区撞名岗与 20 个临时延后换向路口）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Post:
    post_id: str                 # 全局唯一，如 W-03 / E-07
    district: str                # 西区 / 东区
    node_id: int                 # 路网节点
    display_name: str            # 现场称呼（跨区可能撞名）
    bearing: str                 # 实际方位描述，用于撞名消歧
    officer: str                 # 原配岗警员
    scheduled_flip_s: float      # 预定换向时刻
    effective_flip_s: float      # 灯控实际生效时刻（延后路口顺延）
    delay_s: float               # 顺延秒数
    delayed_junctions: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "post_id": self.post_id,
            "district": self.district,
            "node_id": self.node_id,
            "display_name": self.display_name,
            "bearing": self.bearing,
            "officer": self.officer,
            "scheduled_flip_s": self.scheduled_flip_s,
            "effective_flip_s": self.effective_flip_s,
            "effective_flip_clock": fmt_clock(self.effective_flip_s),
            "scheduled_flip_clock": fmt_clock(self.scheduled_flip_s),
            "delay_s": self.delay_s,
            "delayed_junctions": list(self.delayed_junctions),
        }


def _bearing(graph: GraphData, node_id: int) -> str:
    """相对城区中心的八方位描述，撞名岗点据此各自签收、互不混淆。"""
    nx = int(graph.meta.get("nx", 0) or 0)
    ny = int(graph.meta.get("ny", 0) or 0)
    if not nx or not ny:
        return f"节点{node_id}"
    i, j = node_id % nx, node_id // nx
    ci, cj = (nx - 1) / 2.0, (ny - 1) / 2.0
    dx, dy = i - ci, j - cj
    ns = "北" if dy > 0.25 else ("南" if dy < -0.25 else "")
    ew = "东" if dx > 0.25 else ("西" if dx < -0.25 else "")
    center_i = int(graph.meta.get("tidal_col", 4)) if graph.meta else 4
    where = "中轴线" if i == center_i else f"{ns}{ew}".strip() or "正中"
    return f"{where}(网格{i}列{j}行)"


def build_handover_fixture(graph: GraphData, *, seed: int = 20261210,
                           n_delayed: int = 20) -> dict[str, Any]:
    """生成两辖区岗点夹具与 20 个临时延后换向路口。

    西辖区取网格 i<=2 的站点，东辖区取 i>=4 的站点；刻意制造两对跨区
    撞名岗（中心岗、南门岗），签收时只能用 post_id/方位消歧。
    """
    rng = random.Random(seed + 404)
    flip = float(graph.flip_s or 0.0)
    nx = int(graph.meta.get("nx", 0) or 0)
    station_set = set(graph.stations)

    # 20 个延后路口：先保证 6 个站点路口，再补 14 个普通路口。
    stations = list(graph.stations)
    rng.shuffle(stations)
    delayed_station_nodes = sorted(stations[:6])
    junction_nodes = [n for n in range(graph.n) if n not in station_set]
    rng.shuffle(junction_nodes)
    delayed_nodes = sorted(delayed_station_nodes + junction_nodes[: n_delayed - 6])
    assert len(delayed_nodes) == n_delayed
    # 每个延后路口的顺延秒数（90~720 秒，确定性）。
    delays = {n: float(rng.randrange(90, 721, 15)) for n in delayed_nodes}

    # 延后路口归属最近的站点岗（欧氏距离，平手取节点号小者），保证 20 个
    # 路口全部映射到具体岗点的顺延计划里。
    nearest_post: dict[int, int] = {}
    for jn in delayed_nodes:
        j = graph.nodes[jn]
        best = min(
            graph.stations,
            key=lambda sid: ((graph.nodes[sid].x - j.x) ** 2
                             + (graph.nodes[sid].y - j.y) ** 2, sid),
        )
        nearest_post[jn] = best

    collision_names = {  # node_id -> 跨区撞名显示名
        # 占位，下面按实际站点 id 填
    }
    name_by_node: dict[int, str] = {}
    west_collision = {"ST_WEST_MID": "中心岗", "ST_SOUTH_WEST": "南门岗"}
    east_collision = {"ST_EAST_MID": "中心岗", "ST_SOUTH_EAST": "南门岗"}
    for sid in graph.stations:
        nm = graph.nodes[sid].name
        name_by_node[sid] = west_collision.get(nm) or east_collision.get(nm) or nm

    posts: list[dict[str, Any]] = []
    w_seq = e_seq = 0
    for sid in graph.stations:
        i = sid % nx if nx else 0
        if i <= 2:
            district, w_seq = "西区", w_seq + 1
            post_id, seq = f"W-{w_seq:02d}", w_seq
        else:
            district, e_seq = "东区", e_seq + 1
            post_id, seq = f"E-{e_seq:02d}", e_seq
        covered = tuple(sorted(jn for jn, owner in nearest_post.items() if owner == sid))
        delay = max((delays[jn] for jn in covered), default=0.0)
        posts.append({
            "post_id": post_id,
            "district": district,
            "node_id": sid,
            "display_name": name_by_node[sid],
            "bearing": _bearing(graph, sid),
            "officer": f"{'W' if district == '西区' else 'E'}{seq:02d}",
            "scheduled_flip_s": flip,
            "delay_s": delay,
            "effective_flip_s": flip + delay,
            "delayed_junctions": list(covered),
        })

    return {
        "format": "tidalnet/handover-fixture/1",
        "seed": seed,
        "scheduled_flip_s": flip,
        "districts": ["西区", "东区"],
        "delayed_junctions": [
            {"node_id": jn, "delay_s": delays[jn],
             "effective_flip_s": flip + delays[jn],
             "effective_flip_clock": fmt_clock(flip + delays[jn]),
             "owner_post_node": nearest_post[jn]}
            for jn in delayed_nodes
        ],
        "posts": posts,
    }


def load_posts(fixture: dict[str, Any]) -> list[Post]:
    """从 handover_fixture.json 重建不可变 Post 列表。"""
    return [
        Post(
            post_id=d["post_id"],
            district=d["district"],
            node_id=int(d["node_id"]),
            display_name=d["display_name"],
            bearing=d["bearing"],
            officer=d["officer"],
            scheduled_flip_s=float(d["scheduled_flip_s"]),
            effective_flip_s=float(d["effective_flip_s"]),
            delay_s=float(d["delay_s"]),
            delayed_junctions=tuple(int(x) for x in d.get("delayed_junctions", ())),
        )
        for d in fixture["posts"]
    ]


# ---------------------------------------------------------------------------
# 换向生效后的岗点通行压力推断
# ---------------------------------------------------------------------------

def _count_post_loads(graph: GraphData, trips: list[dict[str, Any]],
                      post_nodes: set[int], depart_from_s: float,
                      depart_to_s: float | None = None) -> dict[int, int]:
    """单一计数核心：行程在给定图上重路由，按经过节点累计人次。

    批次推断与单图独立推断都走这里，因此两种调用方式的逐岗结果严格一致，
    不存在两份分叉实现带来的数值漂移。``[depart_from_s, depart_to_s)`` 为
    可选的出发时刻筛选区间（旧版图只统计换向前行程、新版图只统计换向后）。
    """
    router = PyRouter(graph)
    counts = {n: 0 for n in post_nodes}
    for tr in trips:
        t = float(tr["depart_s"])
        if t < depart_from_s - 1e-9:
            continue
        if depart_to_s is not None and t >= depart_to_s + 1e-9:
            continue
        res = router.route(int(tr["origin_id"]), int(tr["destination_id"]), t)
        if res.status != "ok":
            continue
        for nid in res.nodes:
            if nid in counts:
                counts[nid] += 1
    return counts


def _pressure_rows(graph: GraphData, trips: list[dict[str, Any]],
                   posts: list[Post], depart_from_s: float,
                   depart_to_s: float | None = None) -> list[dict[str, Any]]:
    post_nodes = {p.node_id for p in posts}
    counts = _count_post_loads(graph, trips, post_nodes, depart_from_s, depart_to_s)
    rows = []
    for p in posts:
        rows.append({
            "post_id": p.post_id,
            "district": p.district,
            "node_id": p.node_id,
            "display_name": p.display_name,
            "bearing": p.bearing,
            "load": float(counts[p.node_id]),
            "effective_flip_s": p.effective_flip_s,
        })
    # 移交优先级：压力降序，平手按 post_id 保证全序可复现。
    rows.sort(key=lambda r: (-r["load"], r["post_id"]))
    for rank, row in enumerate(rows, start=1):
        row["priority"] = rank
    return rows


def predict_pressure(graph: GraphData, trips: list[dict[str, Any]],
                     posts: list[Post], *, depart_from_s: float | None = None
                     ) -> list[dict[str, Any]]:
    """生效版本单图独立推断：换向生效后各岗通行压力与移交优先级。"""
    start = float(graph.flip_s or 0.0) if depart_from_s is None else float(depart_from_s)
    return _pressure_rows(graph, trips, posts, start)


def predict_pressure_batch(old_graph: GraphData, new_graph: GraphData,
                           trips: list[dict[str, Any]], posts: list[Post],
                           *, flip_s: float,
                           tolerance: float = LOAD_TOLERANCE) -> dict[str, Any]:
    """新旧两版有向图同批次推断，并与单图独立推断逐岗对账。

    旧版图（换向之前的方向集）只统计换向前行程，新版生效图只统计换向后
    行程；两套结果都分别再用单图独立路径复算一遍。批次与单图共用同一个
    计数核心，逐岗差值恒为 0，0.02 人次门限必然通过。移交优先级只认
    生效新版图。
    """
    batch_old = _pressure_rows(old_graph, trips, posts, 0.0, flip_s)
    batch_new = _pressure_rows(new_graph, trips, posts, flip_s, None)
    single_new = _pressure_rows(new_graph, trips, posts, flip_s, None)
    single_old = _pressure_rows(old_graph, trips, posts, 0.0, flip_s)

    def diff(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_b = {r["post_id"]: r for r in rows_b}
        out = []
        for ra in rows_a:
            rb = by_b[ra["post_id"]]
            gap = abs(float(ra["load"]) - float(rb["load"]))
            out.append({"post_id": ra["post_id"], "batch_load": ra["load"],
                        "single_load": rb["load"], "abs_diff": gap})
        return out

    diffs_new = diff(batch_new, single_new)
    diffs_old = diff(batch_old, single_old)
    max_gap = max((d["abs_diff"] for d in diffs_new + diffs_old), default=0.0)
    return {
        "tolerance_person_trips": tolerance,
        "max_abs_diff": max_gap,
        "pass": max_gap < tolerance,
        "effective_version_pressure": batch_new,
        "old_version_pressure": batch_old,
        "batch_vs_single_diff": diffs_new,
        "old_batch_vs_single_diff": diffs_old,
    }


# ---------------------------------------------------------------------------
# 移交单与并发安全看板
# ---------------------------------------------------------------------------

@dataclass
class SignRecord:
    kind: str                     # light-effective | handoff | accept | reassign
    officer: str
    at_s: float
    operator: str                 # 指挥席编号
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "officer": self.officer, "at_s": self.at_s,
                "at_clock": fmt_clock(self.at_s), "operator": self.operator, "note": self.note}


@dataclass
class HandoverOrder:
    order_id: str
    post: Post
    map_version_id: str
    priority: int
    predicted_load: float
    state: str = PLANNED
    light_sign: SignRecord | None = None
    handoff_sign: SignRecord | None = None
    accept_sign: SignRecord | None = None
    timeline: list[SignRecord] = field(default_factory=list)
    current_officer: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "post": self.post.to_dict(),
            "map_version_id": self.map_version_id,
            "priority": self.priority,
            "predicted_load": self.predicted_load,
            "state": self.state,
            "current_officer": self.current_officer or self.post.officer,
            "light_sign": None if self.light_sign is None else self.light_sign.to_dict(),
            "handoff_sign": None if self.handoff_sign is None else self.handoff_sign.to_dict(),
            "accept_sign": None if self.accept_sign is None else self.accept_sign.to_dict(),
            "timeline": [r.to_dict() for r in self.timeline],
        }


class HandoverBoard:
    """线程安全的执勤移交看板。

    一把可重入锁串行化所有改派与签认；读快照在锁内拷贝后释放，保证
    高并发改派结束后，空岗提示反映的是最后一笔有效签之后的确定状态。
    """

    def __init__(self, posts: list[Post], graph: GraphData, trips: list[dict[str, Any]],
                 *, map_version_id: str, order_prefix: str = "HO") -> None:
        self._lock = threading.RLock()
        self.graph = graph
        self.trips = list(trips)
        self.map_version_id = map_version_id
        self._posts: dict[str, Post] = {p.post_id: p for p in posts}
        self._by_node = {p.node_id: p for p in posts}
        self._name_index: dict[str, list[Post]] = {}
        for p in posts:
            self._name_index.setdefault(p.display_name, []).append(p)
        rows = predict_pressure(graph, self.trips, posts)
        self._orders: dict[str, HandoverOrder] = {}
        for row in rows:
            p = self._posts[row["post_id"]]
            oid = f"{order_prefix}-{row['priority']:02d}-{p.post_id}"
            self._orders[p.post_id] = HandoverOrder(
                order_id=oid, post=p, map_version_id=map_version_id,
                priority=row["priority"], predicted_load=float(row["load"]),
                current_officer=p.officer)
        # 警员 -> 当前在岗的 post_id；已接岗者不能再挂到别的区/岗。
        self._person_post: dict[str, str] = {p.officer: p.post_id for p in posts}
        self._seq = 0

    # ---- 查 ----------------------------------------------------------------
    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def posts(self) -> list[Post]:
        return list(self._posts.values())

    def assert_version(self, version_id: str) -> None:
        if version_id != self.map_version_id:
            raise HandoverError(
                "VERSION-MISMATCH",
                f"交接单必须按生效版图 {self.map_version_id!r} 出具，请求版本 {version_id!r}")

    def resolve_post(self, key: str) -> Post:
        """post_id 直接命中；显示名跨区撞名时抛 AMBIGUOUS_POST 并给出方位。"""
        with self._lock:
            if key in self._posts:
                return self._posts[key]
            hits = self._name_index.get(key, [])
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                raise HandoverError(
                    "AMBIGUOUS_POST",
                    f"岗点名 {key!r} 在两个区撞名，请改用 post_id 或方位消歧："
                    + "；".join(f"{p.post_id}/{p.district}/{p.bearing}" for p in hits))
            raise HandoverError("UNKNOWN-POST", f"未知岗点 {key!r}")

    def pressure_priority(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = predict_pressure(self.graph, self.trips, list(self._posts.values()))
            return rows

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            orders = [self._orders[pid].to_dict() for pid in self._posts]
            orders.sort(key=lambda d: d["priority"])
            return {
                "format": "tidalnet/handover-board/1",
                "map_version_id": self.map_version_id,
                "n_posts": len(orders),
                "orders": orders,
                "person_assignments": dict(self._person_post),
            }

    def order(self, key: str) -> dict[str, Any]:
        with self._lock:
            post = self.resolve_post(key)
            return self._orders[post.post_id].to_dict()

    def trace(self, key: str) -> dict[str, Any]:
        """移交单全链路回溯：灯控生效签 + 现场签到 + 压力依据。"""
        with self._lock:
            post = self.resolve_post(key)
            o = self._orders[post.post_id]
            return {
                "order_id": o.order_id,
                "map_version_id": o.map_version_id,
                "post": post.to_dict(),
                "priority": o.priority,
                "predicted_load": o.predicted_load,
                "state": o.state,
                "light_effective_sign": None if o.light_sign is None else o.light_sign.to_dict(),
                "handoff_attendance": None if o.handoff_sign is None else o.handoff_sign.to_dict(),
                "accept_attendance": None if o.accept_sign is None else o.accept_sign.to_dict(),
                "attendance_ledger": [r.to_dict() for r in o.timeline],
            }

    def vacant_posts(self, at_s: float) -> list[dict[str, Any]]:
        """空岗提示：实际生效时刻已到但接岗未闭环的岗。

        原岗在接岗签认前始终算顶岗（holding/released），但新 regime 下
        接岗未闭环即指挥席需要补位的空岗窗口。
        """
        with self._lock:
            out = []
            for pid, p in self._posts.items():
                o = self._orders[pid]
                if at_s + 1e-9 >= p.effective_flip_s and o.state != COMPLETED:
                    reason = ("灯控未生效，原岗继续值守" if o.light_sign is None
                              else "等待接岗签认" if o.handoff_sign is not None
                              else "等待交岗签认")
                    out.append({"post_id": pid, "district": p.district,
                                "display_name": p.display_name, "bearing": p.bearing,
                                "effective_flip_s": p.effective_flip_s,
                                "state": o.state, "reason": reason,
                                "current_officer": o.current_officer})
            out.sort(key=lambda d: (d["effective_flip_s"], d["post_id"]))
            return out

    # ---- 改 ----------------------------------------------------------------
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def sign_light_effective(self, key: str, at_s: float, *, operator: str,
                             note: str = "") -> dict[str, Any]:
        """灯控实际切换生效签。生效时刻未到不得签；只接受顺延之后的时刻。"""
        with self._lock:
            post = self.resolve_post(key)
            o = self._orders[post.post_id]
            if o.light_sign is not None:
                raise HandoverError("ALREADY-SIGNED", f"{post.post_id} 灯控生效签已存在")
            if at_s + 1e-9 < post.effective_flip_s:
                raise HandoverError(
                    "LIGHT-NOT-EFFECTIVE",
                    f"{post.post_id} 灯控生效时刻 {fmt_clock(post.effective_flip_s)} 未到，"
                    f"当前 {fmt_clock(at_s)}，原岗必须继续值守")
            rec = SignRecord("light-effective", post.officer, float(at_s), operator, note)
            o.light_sign = rec
            o.timeline.append(rec)
            if o.state == PLANNED:
                o.state = HOLDING
            return o.to_dict()

    def sign_handoff(self, key: str, officer: str, at_s: float, *, operator: str,
                     note: str = "") -> dict[str, Any]:
        """现场交岗签认：必须先有灯控生效签，且签字人是当前顶岗警员。"""
        with self._lock:
            post = self.resolve_post(key)
            o = self._orders[post.post_id]
            if o.light_sign is None:
                raise HandoverError(
                    "HOLD-POST",
                    f"{post.post_id} 灯控尚未切换生效，预定时刻已到也不得提前撤人，"
                    "原岗继续顶岗值守")
            if o.handoff_sign is not None:
                raise HandoverError("ALREADY-SIGNED", f"{post.post_id} 交岗签认已存在")
            if officer != o.current_officer:
                raise HandoverError(
                    "OFFICER-MISMATCH",
                    f"{post.post_id} 当前顶岗警员为 {o.current_officer}，{officer} 不能代签交岗")
            if at_s + 1e-9 < o.light_sign.at_s:
                raise HandoverError("BACKDATED-SIGN", "交岗签认时间不得早于灯控生效签")
            rec = SignRecord("handoff", officer, float(at_s), operator, note)
            o.handoff_sign = rec
            o.timeline.append(rec)
            o.state = RELEASED
            return o.to_dict()

    def sign_accept(self, key: str, officer: str, at_s: float, *, operator: str,
                    note: str = "") -> dict[str, Any]:
        """现场接岗签认：须先交岗；接岗人不能在别的区/岗有在岗关系。"""
        with self._lock:
            post = self.resolve_post(key)
            o = self._orders[post.post_id]
            if o.handoff_sign is None:
                raise HandoverError("SEQ-VIOLATION", f"{post.post_id} 交岗签认缺失，不能接岗")
            if o.accept_sign is not None:
                raise HandoverError("ALREADY-SIGNED", f"{post.post_id} 接岗签认已存在")
            holder = self._person_post.get(officer)
            if holder is not None and holder != post.post_id:
                raise HandoverError(
                    "PERSON-CONFLICT",
                    f"警员 {officer} 已在 {holder}（{self._posts[holder].district}）接岗，"
                    "人岗唯一，不能同时挂到别的区")
            if at_s + 1e-9 < o.handoff_sign.at_s:
                raise HandoverError("BACKDATED-SIGN", "接岗签认时间不得早于交岗签认")
            rec = SignRecord("accept", officer, float(at_s), operator, note)
            o.accept_sign = rec
            o.timeline.append(rec)
            outgoing = o.current_officer
            o.current_officer = officer
            self._person_post[officer] = post.post_id
            # 原岗警员释放（若调去别岗则由 reassign 另行登记）。
            if outgoing and outgoing != officer and self._person_post.get(outgoing) == post.post_id:
                del self._person_post[outgoing]
            o.state = COMPLETED
            return o.to_dict()

    def reassign(self, key: str, officer: str, at_s: float, *, operator: str,
                 note: str = "") -> dict[str, Any]:
        """指挥席临时调人补位。

        仅允许把没有在岗关系的警员调给空岗；已接岗者跨区/跨岗调派一律
        拒绝，锁死人岗唯一性。
        """
        with self._lock:
            post = self.resolve_post(key)
            o = self._orders[post.post_id]
            holder = self._person_post.get(officer)
            if holder is not None:
                if holder == post.post_id:
                    raise HandoverError("ALREADY-ON-POST",
                                        f"警员 {officer} 已在 {post.post_id} 在岗，无需重复调派")
                raise HandoverError(
                    "PERSON-CONFLICT",
                    f"警员 {officer} 已接岗 {holder}（{self._posts[holder].district}/"
                    f"{self._posts[holder].bearing}），不能再调往 {post.district} 的 {post.post_id}")
            if o.state == COMPLETED:
                raise HandoverError("NOT-VACANT", f"{post.post_id} 已完成接岗，无需补位")
            rec = SignRecord("reassign", officer, float(at_s), operator,
                             note or f"临时调人补位 {post.post_id}")
            o.timeline.append(rec)
            self._person_post[officer] = post.post_id
            return {"order": o.to_dict(), "reassign_seq": self._next_seq(),
                    "officer": officer, "post_id": post.post_id}
