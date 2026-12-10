"""HTTP/JSON contract consumed by tidalnet/web/index.html."""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import unittest
import urllib.request
from http.client import HTTPConnection

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidalnet.server import build_server  # noqa: E402
from tidalnet.service import MapService  # noqa: E402

DATA = ROOT / "data"


def strict_json(raw: bytes):
    def reject_constant(_value):
        raise ValueError("non-strict JSON constant (NaN/Infinity)")

    return json.loads(raw.decode("utf-8"), parse_constant=reject_constant)


class ServerApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = MapService(DATA)
        cls.httpd = build_server(cls.svc, "127.0.0.1", 0)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        cls.svc.close()

    def get(self, path: str) -> tuple[int, bytes]:
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def post(self, path: str, payload: dict) -> tuple[int, dict]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn = HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("POST", path, body=body,
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def test_index_html_served(self):
        status, raw = self.get("/")
        self.assertEqual(status, 200)
        text = raw.decode("utf-8")
        self.assertIn("潮汐车道", text)
        self.assertIn('id="map"', text)
        self.assertIn("/api/query", text)
        self.assertIn("/api/train", text)
        self.assertIn("/api/announce", text)

    def test_health_and_compact_state(self):
        status, raw = self.get("/api/health")
        self.assertEqual(status, 200)
        health = strict_json(raw)
        self.assertTrue(health["ok"])
        self.assertEqual(health["backend"], "native-hybrid")
        status, raw = self.get("/api/state?compact=1")
        self.assertEqual(status, 200)
        state = strict_json(raw)
        self.assertEqual(state["n_nodes"], 54)
        self.assertEqual(state["n_edges"], 186)
        self.assertEqual(len(state["stations"]), 14)
        self.assertEqual(state["flip_s"], 27000.0)
        self.assertEqual(state["flip_clock"], "07:30:00")

    def test_scenarios_endpoint_is_strict_json(self):
        status, raw = self.get("/api/scenarios")
        self.assertEqual(status, 200)
        self.assertNotIn(b"NaN", raw)  # fixture has NaN frozen durations
        doc = strict_json(raw)
        self.assertEqual(doc["count"], 18)

    def test_full_state_shape_for_canvas(self):
        status, raw = self.get("/api/state")
        self.assertEqual(status, 200)
        doc = strict_json(raw)
        self.assertIsInstance(doc["nodes"], list)
        self.assertIsInstance(doc["edges"], list)
        e0 = doc["edges"][0]
        for key in ("id", "u", "v", "tt", "windows", "segment", "role"):
            self.assertIn(key, e0)
        n0 = doc["nodes"][0]
        for key in ("id", "name", "x", "y"):
            self.assertIn(key, n0)

    def test_query_mid_trip_flip(self):
        status, d = self.post("/api/query", {
            "o": "ST_SOUTH_HUB", "d": "ST_NORTH_HUB", "depart": "07:29:55"})
        self.assertEqual(status, 200, d)
        self.assertEqual(d["status"], "ok")
        self.assertEqual(len(d["edges"]), 8)
        self.assertTrue(all(d["legal"]))
        self.assertAlmostEqual(d["duration_s"], 82.83, delta=0.1)
        self.assertEqual(d["clock_arrival"], "07:31:18")
        self.assertIn(d["engine"], {"native-index", "native-td-fallback", "native-td"})
        self.assertEqual(len(d["entries_s"]), len(d["edges"]))

    def test_fast_endpoint(self):
        status, raw = self.get("/api/fast?o=4&d=40&t=26400")
        self.assertEqual(status, 200)
        d = strict_json(raw)
        self.assertEqual(d["status"], "ok")
        self.assertTrue(d["via_index"])
        self.assertGreater(d["duration"], 0)
        self.assertIn("query_ms", d)

    def test_train_compare_contract(self):
        status, d = self.post("/api/train", {"mode": "compare", "skews": [5, -3]})
        self.assertEqual(status, 200, d)
        self.assertEqual(d["mode"], "compare")
        self.assertTrue(d["compare"]["pass"])
        self.assertEqual(d["compare"]["compared"], 90)
        self.assertEqual(d["compare"]["max_gap_min"], 0.0)
        self.assertEqual(len(d["seats"]), 2)
        self.assertIn("mae_s", d["batch_fit"])
        self.assertIn("mae_s", d["partition_fit"])

    def test_reversal_mutation_then_restore(self):
        status, d = self.post("/api/reversal", {"flip": "07:45:00"})
        self.assertEqual(status, 200, d)
        self.assertEqual(d["flip_s"], 27900.0)
        self.assertEqual(d["flip_clock"], "07:45:00")
        status, raw = self.get("/api/state?compact=1")
        self.assertEqual(strict_json(raw)["flip_s"], 27900.0)
        status, d = self.post("/api/reversal", {"flip": "07:30:00"})
        self.assertEqual(d["flip_s"], 27000.0)

    def test_announce_and_v2_query(self):
        status, d = self.post("/api/announce", {})
        self.assertEqual(status, 200, d)
        self.assertEqual(d["version"]["added_edge_ids"], [186, 187])
        self.assertEqual(len(d["version"]["changed_edge_ids"]), 18)
        rev = d["reverify"]
        self.assertEqual(rev["total_routes"], 110)
        self.assertEqual(rev["invalid_under_new_version"], 0)
        self.assertGreater(rev["affected"], 0)
        status, raw = self.get("/api/state?version=v2")
        self.assertEqual(status, 200)
        self.assertEqual(len(strict_json(raw)["edges"]), 188)
        status, q = self.post("/api/query", {
            "o": 12, "d": 30, "depart": 31200, "version": "v2"})
        self.assertEqual(status, 200, q)
        self.assertEqual(q["status"], "ok")
        self.assertTrue(all(q["legal"]))

    def test_unknown_path_404_json(self):
        status, raw = self.get("/api/nope")
        self.assertEqual(status, 404)
        self.assertIn("error", strict_json(raw))


class HandoverApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = MapService(DATA)
        cls.httpd = build_server(cls.svc, "127.0.0.1", 0)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        cls.svc.close()

    def get(self, path: str):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def post(self, path: str, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST", path, body=body,
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    def get_json(self, path: str):
        status, raw = self.get(path)
        return status, json.loads(raw.decode("utf-8"))

    def test_pressure_gate_and_priority_endpoint(self):
        status, doc = self.get_json("/api/handover/pressure")
        self.assertEqual(status, 200)
        self.assertTrue(doc["pass"])
        self.assertLess(doc["max_abs_diff"], 0.02)
        rows = doc["effective_version_pressure"]
        self.assertEqual(len(rows), 14)
        self.assertEqual([r["priority"] for r in rows], list(range(1, 15)))

    def test_ambiguous_name_returns_409_with_bearing_hints(self):
        status, doc = self.get_json("/api/handover/order?post=%E4%B8%AD%E5%BF%83%E5%B2%97")
        self.assertEqual(status, 409)
        self.assertEqual(doc["code"], "AMBIGUOUS_POST")
        ids = {o["post"]["post_id"] for o in self.get_json("/api/handover/orders")[1]["orders"]
               if o["post"]["display_name"] == "中心岗"}
        self.assertEqual(len(ids), 2)
        for pid in ids:
            self.assertIn(pid, doc["error"])

    def test_full_sign_flow_and_trace_via_api(self):
        status, doc = self.get_json("/api/handover/orders")
        self.assertEqual(status, 200)
        target = next(o for o in doc["orders"] if o["state"] == "planned")
        pid = target["post"]["post_id"]
        eff = target["post"]["effective_flip_s"]
        officer = target["post"]["officer"]

        # 灯控未生效先交岗 -> 409 HOLD-POST，原岗继续值守。
        status, doc = self.post("/api/handover/handoff",
                                {"post": pid, "officer": officer, "at": eff + 1})
        self.assertEqual(status, 409)
        self.assertEqual(doc["code"], "HOLD-POST")

        status, doc = self.post("/api/handover/light",
                                {"post": pid, "at": eff, "operator": "指挥席-1"})
        self.assertEqual(status, 200, doc)
        status, doc = self.post("/api/handover/handoff",
                                {"post": pid, "officer": officer, "at": eff + 5})
        self.assertEqual(status, 200, doc)
        status, doc = self.post("/api/handover/accept",
                                {"post": pid, "officer": "FLOW-A", "at": eff + 9})
        self.assertEqual(status, 200, doc)
        self.assertEqual(doc["order"]["state"], "completed")

        status, trace = self.get_json(f"/api/handover/trace?post={pid}")
        self.assertEqual(status, 200)
        self.assertEqual([r["kind"] for r in trace["attendance_ledger"]],
                         ["light-effective", "handoff", "accept"])

    def test_vacant_endpoint_and_reassign_conflict(self):
        status, doc = self.get_json("/api/handover/orders")
        planned = next(o for o in doc["orders"] if o["state"] == "planned")
        pid, eff = planned["post"]["post_id"], planned["post"]["effective_flip_s"]
        # 生效时刻之后、未完成交接 -> 空岗提示。
        status, doc = self.get_json(f"/api/handover/vacant?at={eff + 60}")
        self.assertEqual(status, 200)
        self.assertIn(pid, [v["post_id"] for v in doc["vacant"]])

        # 先把 FLOW-B 调往空岗 A，再试图把同一警员调往另一个岗 -> 人岗唯一拒绝。
        host = doc["vacant"][0]
        status, doc = self.post("/api/handover/reassign",
                                {"post": host["post_id"], "officer": "FLOW-B",
                                 "at": eff + 70})
        self.assertEqual(status, 200, doc)
        other = next(v for v in self.get_json(
            f"/api/handover/vacant?at={eff + 60}")[1]["vacant"]
            if v["post_id"] != host["post_id"])
        status, doc = self.post("/api/handover/reassign",
                                {"post": other["post_id"], "officer": "FLOW-B",
                                 "at": eff + 71})
        self.assertEqual(status, 409)
        self.assertEqual(doc["code"], "PERSON-CONFLICT")

        # 无岗警员补位成功。
        status, doc = self.post("/api/handover/reassign",
                                {"post": other["post_id"], "officer": "FLOAT-C",
                                 "at": eff + 72})
        self.assertEqual(status, 200, doc)
        self.assertEqual(doc["post_id"], other["post_id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
