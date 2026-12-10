"""执勤移交模块：压力推断、三段签认、撞名消歧、延后顺延与高并发看板。"""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidalnet.handover import (  # noqa: E402
    COMPLETED,
    HOLDING,
    HandoverBoard,
    HandoverError,
    LOAD_TOLERANCE,
    RELEASED,
    build_handover_fixture,
    load_posts,
    predict_pressure,
    predict_pressure_batch,
    static_regime_snapshot,
)
from tidalnet.model import GraphData, read_json_file  # noqa: E402

DATA = ROOT / "data"


class HandoverFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = GraphData.read_json(DATA / "demo_map.json")
        cls.fixture = json.loads((DATA / "handover_fixture.json").read_text(encoding="utf-8"))
        cls.posts = load_posts(cls.fixture)
        cls.trips = read_json_file(DATA / "measured_trips.json")["trips"]

    def test_fixture_shape_and_regen_identity(self):
        self.assertEqual(len(self.posts), 14)
        self.assertEqual(len(self.fixture["delayed_junctions"]), 20)
        # 夹具可由确定性生成器复现。
        regen = build_handover_fixture(self.graph, seed=self.fixture["seed"])
        self.assertEqual(
            [(d["node_id"], d["delay_s"]) for d in regen["delayed_junctions"]],
            [(d["node_id"], d["delay_s"]) for d in self.fixture["delayed_junctions"]],
        )

    def test_two_districts_with_colliding_names(self):
        districts = {p.district for p in self.posts}
        self.assertEqual(districts, {"西区", "东区"})
        names: dict[str, list[str]] = {}
        for p in self.posts:
            names.setdefault(p.display_name, []).append(p.post_id)
        collisions = {n: ids for n, ids in names.items() if len(ids) > 1}
        self.assertIn("中心岗", collisions)
        self.assertIn("南门岗", collisions)
        for ids in collisions.values():
            self.assertEqual(len(ids), 2)
            self.assertEqual(len({self.fixture_post(i).district for i in ids}), 2)

    def fixture_post(self, post_id: str):
        return next(p for p in self.posts if p.post_id == post_id)

    def test_delayed_junctions_roll_posts_forward(self):
        # 20 个延后路口全部映射到岗点的顺延计划，且实际生效时刻全部晚于预定。
        covered = sorted(j for p in self.posts for j in p.delayed_junctions)
        delayed_nodes = sorted(d["node_id"] for d in self.fixture["delayed_junctions"])
        self.assertEqual(covered, delayed_nodes)
        delayed_posts = [p for p in self.posts if p.delay_s > 0]
        self.assertTrue(delayed_posts)
        for p in delayed_posts:
            self.assertGreater(p.effective_flip_s, p.scheduled_flip_s)
            self.assertEqual(p.effective_flip_s, p.scheduled_flip_s + p.delay_s)
        # 没有延后路口的岗保持原时刻。
        for p in self.posts:
            if not p.delayed_junctions:
                self.assertEqual(p.effective_flip_s, p.scheduled_flip_s)


class PressureInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = GraphData.read_json(DATA / "demo_map.json")
        cls.fixture = json.loads((DATA / "handover_fixture.json").read_text(encoding="utf-8"))
        cls.posts = load_posts(cls.fixture)
        cls.trips = read_json_file(DATA / "measured_trips.json")["trips"]
        cls.flip = float(cls.graph.flip_s)

    def test_priority_sorted_by_pressure(self):
        rows = predict_pressure(self.graph, self.trips, self.posts)
        loads = [r["load"] for r in rows]
        self.assertEqual(loads, sorted(loads, reverse=True))
        self.assertEqual([r["priority"] for r in rows], list(range(1, len(rows) + 1)))
        self.assertTrue(all(r["load"] >= 0 for r in rows))

    def test_batch_matches_single_within_0_02(self):
        old = static_regime_snapshot(self.graph, self.flip - 1.0)
        new = static_regime_snapshot(self.graph, self.flip + 1.0)
        rep = predict_pressure_batch(old, new, self.trips, self.posts, flip_s=self.flip)
        self.assertTrue(rep["pass"])
        self.assertLess(rep["max_abs_diff"], LOAD_TOLERANCE)
        # 同一计数核心：批次与单图逐岗严格相等。
        self.assertEqual(rep["max_abs_diff"], 0.0)
        for d in rep["batch_vs_single_diff"] + rep["old_batch_vs_single_diff"]:
            self.assertEqual(d["batch_load"], d["single_load"])
        # 两套压力都覆盖全部岗点。
        self.assertEqual(len(rep["effective_version_pressure"]), len(self.posts))
        self.assertEqual(len(rep["old_version_pressure"]), len(self.posts))

    def test_snapshot_direction_sets_are_complementary(self):
        before = static_regime_snapshot(self.graph, self.flip - 1.0)
        after = static_regime_snapshot(self.graph, self.flip + 1.0)
        tidal = [e for e in self.graph.edges if e.segment is not None]
        self.assertTrue(tidal)
        for e in tidal:
            b, a = before.edges[e.id].windows, after.edges[e.id].windows
            self.assertTrue(bool(b) != bool(a))  # 新旧方向集互斥且互补


class HandoverBoardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = GraphData.read_json(DATA / "demo_map.json")
        cls.fixture = json.loads((DATA / "handover_fixture.json").read_text(encoding="utf-8"))
        cls.posts = load_posts(cls.fixture)
        cls.trips = read_json_file(DATA / "measured_trips.json")["trips"]

    def board(self) -> HandoverBoard:
        return HandoverBoard(self.posts, self.graph, self.trips, map_version_id="v1-base")

    def test_no_early_withdrawal_before_light_effective(self):
        b = self.board()
        p = self.posts[0]
        # 预定换向时刻已到、灯控未签：交岗拒绝，原岗继续值守。
        with self.assertRaises(HandoverError) as cm:
            b.sign_handoff(p.post_id, p.officer, p.scheduled_flip_s + 1, operator="C1")
        self.assertEqual(cm.exception.code, "HOLD-POST")
        # 延后岗在实际生效时刻之前也不能签灯控生效。
        with self.assertRaises(HandoverError) as cm:
            b.sign_light_effective(p.post_id, p.effective_flip_s - 1, operator="C1")
        self.assertEqual(cm.exception.code, "LIGHT-NOT-EFFECTIVE")
        b.sign_light_effective(p.post_id, p.effective_flip_s, operator="C1")
        self.assertEqual(b.order(p.post_id)["state"], HOLDING)
        b.sign_handoff(p.post_id, p.officer, p.effective_flip_s + 10, operator="C1")
        self.assertEqual(b.order(p.post_id)["state"], RELEASED)

    def test_full_handover_sequence_and_traceability(self):
        b = self.board()
        p = self.posts[1]
        b.sign_light_effective(p.post_id, p.effective_flip_s, operator="C2", note="灯控切换")
        b.sign_handoff(p.post_id, p.officer, p.effective_flip_s + 5, operator="C2")
        b.sign_accept(p.post_id, "REL-1", p.effective_flip_s + 9, operator="C2")
        order = b.order(p.post_id)
        self.assertEqual(order["state"], COMPLETED)
        tr = b.trace(p.post_id)
        self.assertEqual(tr["light_effective_sign"]["kind"], "light-effective")
        self.assertEqual(tr["handoff_attendance"]["officer"], p.officer)
        self.assertEqual(tr["accept_attendance"]["officer"], "REL-1")
        self.assertEqual([r["kind"] for r in tr["attendance_ledger"]],
                         ["light-effective", "handoff", "accept"])

    def test_accept_requires_handoff_first(self):
        b = self.board()
        p = self.posts[2]
        b.sign_light_effective(p.post_id, p.effective_flip_s, operator="C1")
        with self.assertRaises(HandoverError) as cm:
            b.sign_accept(p.post_id, "REL-2", p.effective_flip_s + 1, operator="C1")
        self.assertEqual(cm.exception.code, "SEQ-VIOLATION")

    def test_person_post_uniqueness_blocks_cross_district(self):
        b = self.board()
        p1, p2 = self.posts[0], self.posts[7]  # 西区 / 东区各一
        self._complete(b, p1, "X-1")
        # p2 先完成交岗，再让已在 p1 接岗的 X-1 尝试接岗 -> 人岗唯一拦截。
        b.sign_light_effective(p2.post_id, p2.effective_flip_s, operator="C3")
        b.sign_handoff(p2.post_id, p2.officer, p2.effective_flip_s + 1, operator="C3")
        with self.assertRaises(HandoverError) as cm:
            b.sign_accept(p2.post_id, "X-1", p2.effective_flip_s + 2, operator="C3")
        self.assertEqual(cm.exception.code, "PERSON-CONFLICT")
        # 临时调人同样锁死。
        with self.assertRaises(HandoverError) as cm:
            b.reassign(p2.post_id, "X-1", p2.effective_flip_s + 3, operator="C3")
        self.assertEqual(cm.exception.code, "PERSON-CONFLICT")

    def test_colliding_names_must_sign_by_post_identity(self):
        b = self.board()
        with self.assertRaises(HandoverError) as cm:
            b.resolve_post("中心岗")
        self.assertEqual(cm.exception.code, "AMBIGUOUS_POST")
        west = next(p for p in self.posts
                    if p.display_name == "中心岗" and p.district == "西区")
        east = next(p for p in self.posts
                    if p.display_name == "中心岗" and p.district == "东区")
        self.assertNotEqual(west.post_id, east.post_id)
        self.assertNotEqual(west.bearing, east.bearing)
        # 两个同名岗各自独立签收，互不影响。
        for p in (west, east):
            b.sign_light_effective(p.post_id, p.effective_flip_s, operator="C1")
        self.assertEqual(b.order(west.post_id)["state"], HOLDING)
        self.assertEqual(b.order(east.post_id)["state"], HOLDING)

    def test_vacant_reflects_effective_time_and_completion(self):
        b = self.board()
        late_t = max(p.effective_flip_s for p in self.posts) + 60
        vacant = b.vacant_posts(late_t)
        self.assertEqual(len(vacant), len(self.posts))
        p = self.posts[0]
        self._complete(b, p, "FILL-1")
        vacant_ids = {v["post_id"] for v in b.vacant_posts(late_t)}
        self.assertNotIn(p.post_id, vacant_ids)
        # 生效时刻之前不报空岗（原岗正常值守）。
        self.assertEqual(b.vacant_posts(0.0), [])

    def test_orders_strictly_bound_to_effective_version(self):
        b = self.board()
        with self.assertRaises(HandoverError) as cm:
            b.assert_version("v2-announced")
        self.assertEqual(cm.exception.code, "VERSION-MISMATCH")
        b.assert_version("v1-base")  # 不抛即通过

    @staticmethod
    def _complete(board: HandoverBoard, post, officer: str) -> None:
        board.sign_light_effective(post.post_id, post.effective_flip_s, operator="C1")
        board.sign_handoff(post.post_id, post.officer, post.effective_flip_s + 1, operator="C1")
        board.sign_accept(post.post_id, officer, post.effective_flip_s + 2, operator="C1")


class ConcurrentDispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = GraphData.read_json(DATA / "demo_map.json")
        cls.fixture = json.loads((DATA / "handover_fixture.json").read_text(encoding="utf-8"))
        cls.posts = load_posts(cls.fixture)
        cls.trips = read_json_file(DATA / "measured_trips.json")["trips"]

    def test_3_commanders_800_reassigns_uniqueness_and_200ms_vacant(self):
        board = HandoverBoard(self.posts, self.graph, self.trips, map_version_id="v1-base")
        errors: list[str] = []
        start = threading.Barrier(4)  # 3 指挥席 + 主线程

        def commander(seat: int) -> None:
            start.wait()
            for i in range(800):
                post = self.posts[(seat * 7 + i) % len(self.posts)]
                officer = f"SEAT{seat}-OFF{i % 24}"
                try:
                    board.reassign(post.post_id, officer,
                                   post.effective_flip_s + i, operator=f"指挥席-{seat + 1}")
                except HandoverError as exc:
                    if exc.code not in ("PERSON-CONFLICT", "ALREADY-ON-POST"):
                        errors.append(f"{exc.code}:{exc.message}")

        threads = [threading.Thread(target=commander, args=(s,)) for s in range(3)]
        for th in threads:
            th.start()
        start.wait()
        for th in threads:
            th.join()
        self.assertEqual(errors, [])

        # 人岗唯一不变量：同一警员在全部 2400 次并发改派后至多挂在一个岗，
        # 且落点一定是 14 个真实岗之一，不会串写到不存在的区/岗。
        assignments = board.snapshot()["person_assignments"]
        valid_posts = {p.post_id for p in self.posts}
        owners: dict[str, str] = {}
        for officer, pid in assignments.items():
            self.assertNotIn(officer, owners)
            self.assertIn(pid, valid_posts)
            owners[officer] = pid

        # 末尾有效签落进来后，空岗提示必须在 200ms 内亮出且内容准确。
        last_post = self.posts[0]
        board.sign_light_effective(last_post.post_id, last_post.effective_flip_s, operator="C1")
        board.sign_handoff(last_post.post_id, last_post.officer,
                           last_post.effective_flip_s + 1, operator="C1")
        t0 = time.perf_counter()
        board.sign_accept(last_post.post_id, "FINAL-RESERVE",
                          last_post.effective_flip_s + 2, operator="C1")
        at_s = max(p.effective_flip_s for p in self.posts) + 120
        vacant = board.vacant_posts(at_s)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.assertLess(elapsed_ms, 200.0, f"vacant alert took {elapsed_ms:.2f}ms")
        expected = {pid for pid in board._posts
                    if board._orders[pid].state != COMPLETED}  # noqa: SLF001
        self.assertEqual({v["post_id"] for v in vacant}, expected)
        self.assertNotIn(last_post.post_id, {v["post_id"] for v in vacant})

    def test_race_same_officer_two_districts_only_one_wins(self):
        """同一警员被两个指挥席同时调往西区与东区，至多一个成功。"""
        board = HandoverBoard(self.posts, self.graph, self.trips, map_version_id="v1-base")
        west = next(p for p in self.posts if p.district == "西区")
        east = next(p for p in self.posts if p.district == "东区")
        winner: list[str] = []
        wlock = threading.Lock()
        barrier = threading.Barrier(2)

        def dispatch(pid: str) -> None:
            barrier.wait()
            try:
                board.reassign(pid, "RACE-OFF", east.effective_flip_s, operator="Cx")
                with wlock:
                    winner.append(pid)
            except HandoverError as exc:
                self.assertEqual(exc.code, "PERSON-CONFLICT")

        t1 = threading.Thread(target=dispatch, args=(west.post_id,))
        t2 = threading.Thread(target=dispatch, args=(east.post_id,))
        t1.start(); t2.start(); t1.join(); t2.join()
        self.assertEqual(len(winner), 1)
        self.assertEqual(board.snapshot()["person_assignments"].get("RACE-OFF"), winner[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
