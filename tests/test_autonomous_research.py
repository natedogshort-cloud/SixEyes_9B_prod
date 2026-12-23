from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings
from app.engine import MockSixEyesEngine
from app.online_rl import OnlineRLConfig
from app.research_agent import (
    AutonomousResearchAgent,
    ResearchConfig,
    parse_step1_output,
    parse_step2_output,
    verify_step1,
    verify_step2,
)
from app.research_db import ResearchDB
from app.research_seeds import DEFAULT_PACK_ID, SPECIALIZED_SEED_PACKS, get_seed_pack
from app.research_tools import (
    ToolResult,
    _is_safe_public_url,
    dispatch_research_tool,
    list_local_docs,
    tool_arxiv,
    tool_local_docs,
    tool_python_sandbox,
    tool_web_search,
    tool_wikipedia,
)


class TestResearchToolsSecurity(unittest.TestCase):
    def test_python_sandbox_allows_safe_math_and_assertions(self):
        res = tool_python_sandbox(
            "import math\nvals = [math.exp(-0.5 * k) for k in range(5)]\n"
            "assert vals[0] == 1.0 and vals[-1] < 0.2\nprint(f'sum={sum(vals):.4f}')"
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.python_exit_code, 0)
        self.assertIn("sum=", res.python_stdout)

    def test_python_sandbox_blocks_dangerous_code(self):
        bad_snippets = [
            "import os\nprint(os.listdir('.'))",
            "import subprocess\nsubprocess.run(['ls'])",
            "import socket\nsocket.socket()",
            "import operator\noperator.attrgetter('__class__')(1)",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "().__class__.__bases__[0].__subclasses__()",
            "__import__('os').system('echo pwn')",
            "g = (x for x in [1])\nprint(g.gi_frame.f_back.f_globals)",
            "'{0.__class__}'.format(1)",
            "import math\nprint(math._private)",
        ]
        for code in bad_snippets:
            res = tool_python_sandbox(code)
            self.assertFalse(res.ok, f"Should have blocked: {code}")

    def test_python_sandbox_caps_stdout_flood(self):
        res = tool_python_sandbox("for i in range(50000):\n    print('A' * 200)", timeout_sec=3.0)
        self.assertLessEqual(len(res.python_stdout), 2000)

    def test_python_sandbox_enforces_timeout(self):
        res = tool_python_sandbox("x = 0\nwhile True:\n    x += 1\n", timeout_sec=1.0)
        self.assertFalse(res.ok)
        self.assertEqual(res.python_exit_code, 124)

    def test_ssrf_guard_blocks_private_cgnat_and_local_targets(self):
        unsafe = [
            "http://127.0.0.1:8000/api/status",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/internal",
            "http://[::ffff:127.0.0.1]/admin",
            "http://10.0.0.1/",
            "http://192.168.1.1/",
            "file:///etc/passwd",
            "ftp://example.com/file",
        ]
        for u in unsafe:
            self.assertFalse(_is_safe_public_url(u), f"SSRF guard should block {u}")

    def test_local_docs_search_and_symlink_confinement(self):
        with tempfile.TemporaryDirectory() as td:
            docs_dir = Path(td) / "docs"
            docs_dir.mkdir()
            outside = Path(td) / "secret.txt"
            outside.write_text("TOP SECRET OUTSIDE FILE plasticity", encoding="utf-8")
            (docs_dir / "escape.txt").symlink_to(outside)
            (docs_dir / "notes.md").write_text(
                "Synaptic consolidation uses metaplasticity thresholds to limit catastrophic forgetting.\n\n"
                "Protected gate slots preserve high-utility features across tasks. "
                "When dopamine novelty spikes, plastic slots potentiate rapidly. "
                "When serotonin stability dominates, verified slots consolidate. "
                "This dual-timescale equilibrium sustains continual adaptation.",
                encoding="utf-8",
            )
            listed = list_local_docs(docs_dir)
            self.assertEqual([d["path"] for d in listed], ["notes.md"])

            res = tool_local_docs("synaptic consolidation metaplasticity", docs_dir)
            self.assertTrue(res.ok)
            self.assertIn("notes.md", res.title)
            self.assertNotIn("TOP SECRET", res.evidence_text)
            self.assertIsNotNone(res.held_out_setup)
            self.assertIsNotNone(res.held_out_target)

    def test_mocked_wiki_arxiv_and_web_parsers(self):
        wiki_search = json.dumps({"query": {"search": [{"title": "Synaptic plasticity", "snippet": "stub"}]}})
        wiki_extract = json.dumps(
            {
                "query": {
                    "pages": {
                        "1": {
                            "title": "Synaptic plasticity",
                            "fullurl": "https://en.wikipedia.org/wiki/Synaptic_plasticity",
                            "extract": (
                                "Synaptic plasticity is the ability of synapses to strengthen or weaken over time. "
                                "Long-term potentiation depends on NMDA receptor activation and calcium influx. "
                                "Metaplasticity regulates the threshold for subsequent synaptic modification. "
                                "Together these mechanisms stabilize memory traces without halting adaptation."
                            ),
                        }
                    }
                }
            }
        )
        with mock.patch("app.research_tools._http_get_text", side_effect=[wiki_search, wiki_extract]):
            rw = tool_wikipedia("synaptic plasticity")
            self.assertTrue(rw.ok)
            self.assertEqual(rw.title, "Synaptic plasticity")
            self.assertIsNotNone(rw.held_out_target)

        arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>http://arxiv.org/abs/2501.00001v1</id>
            <published>2025-01-01T00:00:00Z</published>
            <title>Gated Consolidation in Continual Learning</title>
            <summary>Continual learning suffers from catastrophic forgetting under non-stationary streams. Sparse gating limits parameter overlap across sequential domains. Protected gate slots preserve stable features while retaining plastic capacity. Empirical evaluations confirm strong retention and fast transfer.</summary>
            <author><name>A. Researcher</name></author>
          </entry>
        </feed>"""
        with mock.patch("app.research_tools._http_get_text", return_value=arxiv_xml):
            ra = tool_arxiv("gated consolidation continual learning")
            self.assertTrue(ra.ok)
            self.assertIn("Gated Consolidation", ra.title)
            self.assertIsNotNone(ra.held_out_target)

        # Reject XML DOCTYPE/XXE payloads
        with mock.patch("app.research_tools._http_get_text", return_value="<!DOCTYPE foo><feed/>"):
            ra_bad = tool_arxiv("xxe test")
            self.assertFalse(ra_bad.ok)

        ddg_html = (
            '<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fpaper">'
            "Sparse Gating Notes</a>"
            '<a class="result__snippet">Detailed analysis of k-WTA sparsity bounds and capacity.</a>'
        )
        with mock.patch("app.research_tools._http_get_text", return_value=ddg_html):
            rs = tool_web_search("k-WTA sparsity bounds")
            self.assertTrue(rs.ok)
            self.assertEqual(rs.urls, ["https://example.org/paper"])


class TestVerifiersAndConfig(unittest.TestCase):
    def test_seed_packs_are_compact_and_specialized(self):
        self.assertIn(DEFAULT_PACK_ID, SPECIALIZED_SEED_PACKS)
        for pid, pack in SPECIALIZED_SEED_PACKS.items():
            self.assertLessEqual(len(pack.seeds), 6, f"Pack {pid} should remain focused, not a broad dataset")
            self.assertGreaterEqual(len(pack.seeds), 4)
            self.assertGreaterEqual(len(pack.domain_keywords), 10)

    def test_online_rl_config_extrinsic_bounds(self):
        cfg = OnlineRLConfig().validated_update(
            {"extrinsic_weight": 0.85, "extrinsic_slot_gate": True, "keep_rollback_snapshots": 5}
        )
        self.assertEqual(cfg.extrinsic_weight, 0.85)
        self.assertTrue(cfg.extrinsic_slot_gate)
        self.assertEqual(cfg.keep_rollback_snapshots, 5)
        with self.assertRaises(ValueError):
            cfg.validated_update({"extrinsic_weight": 5.0})

    def test_step1_and_step2_verifiers_reward_directness_and_penalize_filler(self):
        good1 = parse_step1_output(
            "PREDICTION: Sparse k-WTA gating bounds representation overlap below 20%.\n"
            "ACTION: PYTHON(print(round(1/5, 2)))"
        )
        r_good1, _ = verify_step1(good1, enabled_sources=["wiki", "python"], question="How does k-WTA sparsity bound overlap?")
        bad1 = parse_step1_output("Sure! Great question! As an AI, I hope this helps you understand gating!")
        r_bad1, _ = verify_step1(bad1, enabled_sources=["wiki", "python"], question="How does k-WTA sparsity bound overlap?")
        self.assertGreater(r_good1, 0.7)
        self.assertLess(r_bad1, 0.0)

        py_ok = ToolResult(
            source="python",
            query="import math; vals = [math.exp(-0.2*k) for k in range(5)]; assert vals[0] == 1.0 and vals[-1] < 0.5; print(f'decay_sum={sum(vals):.4f}')",
            ok=True,
            evidence_text="[Python Sandbox exit=0]\n42 decay_sum=5.4321 stability variance 0.12",
            python_exit_code=0,
            python_stdout="42 decay_sum=5.4321",
        )
        good2 = parse_step2_output(
            "**VERDICT:** **CONFIRMED**\n"
            "**DIRECT_RESULT:** Numerical execution yielded decay_sum=5.4321 with variance 0.12, confirming bounded exponential consolidation stability.\n"
            "**NEXT_QUESTION:** How does decay_sum scale when decay rate doubles?"
        )
        self.assertEqual(good2["verdict"], "CONFIRMED")
        r_good2, m2 = verify_step2(good2, tool_result=py_ok, prediction=good1["prediction"])
        self.assertGreater(r_good2, 0.6)
        self.assertTrue(m2["python_passed"])

        # Trivial print-only Python snippet cannot farm high reward
        py_trivial = ToolResult(
            source="python",
            query="print('bounded exponential consolidation stability variance 0.12')",
            ok=True,
            evidence_text="[Python Sandbox exit=0]\nbounded exponential consolidation stability variance 0.12",
            python_exit_code=0,
            python_stdout="bounded exponential consolidation stability variance 0.12",
        )
        r_triv, m_triv = verify_step2(good2, tool_result=py_trivial, prediction=good1["prediction"])
        self.assertIn("python_trivial_print", m_triv["notes"])
        self.assertLess(r_triv, r_good2 - 0.3)

        py_fail = ToolResult(source="python", query="1/0", ok=False, python_exit_code=1, error="ZeroDivisionError")
        r_fail2, m2_fail = verify_step2(good2, tool_result=py_fail, prediction=good1["prediction"])
        self.assertLess(r_fail2, 0.0)
        self.assertIn("verdict_contradicts_python_fail", m2_fail["notes"])
        self.assertFalse(m2_fail["python_passed"])

        # Apostrophes in natural-language queries & Markdown bold headers parse cleanly
        apostrophe_step1 = parse_step1_output(
            "**PREDICTION:** Pollard's rho factors 64-bit composites in O(n^1/4) expected steps.\n"
            "**ACTION:** WIKI(Pollard's rho algorithm)"
        )
        self.assertEqual(apostrophe_step1["action_type"], "wiki")
        self.assertEqual(apostrophe_step1["action_query"], "Pollard's rho algorithm")


class TestAutonomousResearchEndToEnd(unittest.TestCase):
    def test_end_to_end_episodes_graduation_and_watchdog_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            env = {
                "WORKSPACE_DIR": td,
                "MOCK_MODEL": "1",
                "APP_USERNAME": "tester",
                "APP_PASSWORD": "test-password-123",
                "SESSION_SECRET": "test-secret-xyz",
                "DEFAULT_ONLINE_AUTO_SAVE_EVERY": "2",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                settings = load_settings()
                engine = MockSixEyesEngine(settings)
                engine.load()
                docs_dir = settings.research_local_docs_dir
                docs_dir.mkdir(parents=True, exist_ok=True)
                (docs_dir / "continual.md").write_text(
                    "Synaptic consolidation methods such as EWC, Synaptic Intelligence, and metaplasticity "
                    "protect high-importance parameters from catastrophic forgetting during sequential training. "
                    "Dopamine TD-errors drive rapid exploration on novel inputs while serotonin stabilizes "
                    "resonant gated representations. Sparse k-WTA routing prevents interference across tasks. "
                    "DeltaNet fast-weight updates compress context into bounded recurrent memory matrices.",
                    encoding="utf-8",
                )

                rdb = ResearchDB(settings.research_db_path)
                agent = AutonomousResearchAgent(
                    engine=engine,
                    db=rdb,
                    local_docs_dir=docs_dir,
                    initial_config=ResearchConfig(
                        active_pack="bio-continual-learning",
                        enabled_sources=["local", "python"],
                        auto_graduate_option3=True,
                        option3_graduate_after_verified=2,
                        watchdog_every=2,
                        watchdog_nll_max_drift=0.5,
                        pause_between_episodes_sec=0.0,
                    ),
                )

                # Run 3 episodes end-to-end (local docs + python sandbox)
                for _ in range(3):
                    ep = agent.run_one_episode()
                    self.assertIsNotNone(ep)
                    self.assertIn(ep["status"], ("verified", "unverified"))
                    self.assertTrue(ep["online"]["t1_eval_ran"])
                    self.assertIsNotNone(ep["online"]["r_ext"])

                st = agent.get_status()
                self.assertEqual(st["stats"]["episodes_total"], 3)
                self.assertGreaterEqual(st["stats"]["verified_findings"], 2)
                # Should have auto-graduated Option 2 -> Option 3 after 2 verified findings!
                self.assertEqual(engine.get_online_state()["config"]["rl_mode"], "option3")
                # Watchdog should have run at episode 2 and created healthy snapshot(s)
                self.assertGreaterEqual(len(st["watchdog"]["runs"]), 1)
                self.assertTrue(st["watchdog"]["runs"][0]["healthy"])
                self.assertGreaterEqual(len(st["snapshots"]), 1)

                # Double-start must NOT deadlock (CRITICAL review regression test)
                st_a = agent.start()
                st_b = agent.start()
                self.assertEqual(st_a["state"], "running")
                self.assertEqual(st_b["state"], "running")
                agent.stop_and_join(timeout=3.0)

                # Auto-saves must NOT evict the pinned verified healthy watchdog snapshot, and rollback must not ping-pong
                engine.save_online_weights(tag="watchdog_healthy", healthy=True)
                for _ in range(5):
                    time.sleep(0.01)
                    engine.save_online_weights(tag="auto", healthy=False)
                snaps_after_autos = engine.list_online_snapshots()
                self.assertTrue(any(s["healthy"] and s["tag"] == "watchdog_healthy" for s in snaps_after_autos))

                # Simulate severe NLL drift and verify watchdog auto-rolls back to a healthy snapshot (not an unverified auto-save!)
                with mock.patch.object(
                    engine, "score_text_nll", return_value={"nll": 5.5, "tokens": 20, "open_mean": 70.0}
                ):
                    wd = agent.run_watchdog_check(episode_num=99)
                    self.assertFalse(wd["healthy"])
                    self.assertTrue(wd["rolled_back"])
                    self.assertTrue(wd["snapshot_name"].startswith("snap_"))
                    rb_snap = next(s for s in engine.list_online_snapshots() if s["snapshot_dir"] == wd["snapshot_name"])
                    self.assertTrue(rb_snap["healthy"])


class TestFastAPIResearchIntegration(unittest.TestCase):
    def test_fastapi_research_endpoints_with_auth(self):
        import asyncio

        async def _asgi_request(app, method: str, path: str, body: dict | None = None, cookie: str = ""):
            raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
            headers = [(b"host", b"testserver")]
            if body is not None:
                headers.append((b"content-type", b"application/json"))
            if cookie:
                headers.append((b"cookie", cookie.encode("utf-8")))
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method.upper(),
                "scheme": "http",
                "path": path.split("?", 1)[0],
                "raw_path": path.split("?", 1)[0].encode("utf-8"),
                "query_string": (path.split("?", 1)[1] if "?" in path else "").encode("utf-8"),
                "headers": headers,
                "client": ("127.0.0.1", 50000),
                "server": ("testserver", 80),
            }
            sent = False
            status_code = 500
            resp_headers: list[tuple[bytes, bytes]] = []
            chunks: list[bytes] = []

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(message):
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = int(message["status"])
                    resp_headers.extend(message.get("headers", []))
                elif message["type"] == "http.response.body":
                    chunks.append(message.get("body", b""))

            await app(scope, receive, send)
            text = b"".join(chunks).decode("utf-8", errors="replace")
            try:
                parsed = json.loads(text) if text else None
            except Exception:
                parsed = text
            set_cookie = ""
            for k, v in resp_headers:
                if k.lower() == b"set-cookie":
                    set_cookie = v.decode("utf-8").split(";", 1)[0]
            return status_code, parsed, set_cookie

        async def _run_all():
            with tempfile.TemporaryDirectory() as td:
                env = {
                    "WORKSPACE_DIR": td,
                    "MOCK_MODEL": "1",
                    "APP_USERNAME": "tester",
                    "APP_PASSWORD": "test-password-123",
                    "SESSION_SECRET": "test-secret-xyz",
                }
                with mock.patch.dict(os.environ, env, clear=False):
                    from app.main import create_app

                    settings = load_settings()
                    settings.research_local_docs_dir.mkdir(parents=True, exist_ok=True)
                    (settings.research_local_docs_dir / "ref.md").write_text(
                        "Synaptic consolidation and k-WTA gating preserve specialized neural circuits cleanly. "
                        "Dopamine novelty and serotonin resonance balance exploration and consolidation. "
                        "DeltaNet fast-weight linear attention updates compress long-range context efficiently. "
                        "Compression-progress curiosity avoids noisy-TV traps numerically.",
                        encoding="utf-8",
                    )
                    app = create_app(settings)
                    app.state.engine.load()

                    # Unauthenticated access must fail
                    sc0, _, _ = await _asgi_request(app, "GET", "/api/research")
                    self.assertEqual(sc0, 401)

                    # Login
                    scl, _, cookie = await _asgi_request(
                        app,
                        "POST",
                        "/api/auth/login",
                        {"username": "tester", "password": "test-password-123", "remember": True},
                    )
                    self.assertEqual(scl, 200)
                    self.assertTrue(cookie.startswith("sixeyes_session="))

                    # Read research state & configure local+python sources
                    scg, data, _ = await _asgi_request(app, "GET", "/api/research", cookie=cookie)
                    self.assertEqual(scg, 200)
                    self.assertEqual(data["config"]["active_pack"], DEFAULT_PACK_ID)
                    self.assertEqual(len(data["seed_packs"]), len(SPECIALIZED_SEED_PACKS))

                    scp, _, _ = await _asgi_request(
                        app,
                        "PATCH",
                        "/api/research/config",
                        {"enabled_sources": ["local", "python"], "watchdog_every": 1},
                        cookie=cookie,
                    )
                    self.assertEqual(scp, 200)

                    # Add custom specialized seed
                    scs, _, _ = await _asgi_request(
                        app,
                        "POST",
                        "/api/research/seeds",
                        {"question": "How do metaplastic gating thresholds prevent dead-unit collapse numerically?"},
                        cookie=cookie,
                    )
                    self.assertEqual(scs, 200)

                    # Trigger 1 async episode and wait for completion
                    scstep, _, _ = await _asgi_request(app, "POST", "/api/research/step", cookie=cookie)
                    self.assertEqual(scstep, 200)
                    for _ in range(80):
                        _, st, _ = await _asgi_request(app, "GET", "/api/research", cookie=cookie)
                        if st["state"] == "idle":
                            break
                        await asyncio.sleep(0.05)
                    _, st, _ = await _asgi_request(app, "GET", "/api/research", cookie=cookie)
                    self.assertEqual(st["stats"]["episodes_total"], 1)
                    self.assertGreaterEqual(len(st["snapshots"]), 1)

                    # Export notebook JSON
                    sce, exp_data, _ = await _asgi_request(app, "GET", "/api/research/export", cookie=cookie)
                    self.assertEqual(sce, 200)
                    self.assertEqual(len(exp_data["findings"]), 1)

                    # Status includes compact research summary
                    scst, status_data, _ = await _asgi_request(app, "GET", "/api/status", cookie=cookie)
                    self.assertEqual(scst, 200)
                    self.assertIn("research", status_data)

                    # Invalid pack_id on export/reset must return 400 (no header injection or HTTP 500)
                    sce_bad, _, _ = await _asgi_request(
                        app, "GET", "/api/research/export?pack_id=bad%22%3Bevil", cookie=cookie
                    )
                    self.assertEqual(sce_bad, 400)
                    scrs_bad, _, _ = await _asgi_request(
                        app, "POST", "/api/research/reset", {"pack_id": "nonexistent-pack", "reseed": True}, cookie=cookie
                    )
                    self.assertEqual(scrs_bad, 400)

                    # Manual rollback & reset endpoints
                    scrb, rb_data, _ = await _asgi_request(app, "POST", "/api/research/rollback", {}, cookie=cookie)
                    self.assertEqual(scrb, 200)
                    self.assertTrue(rb_data["snapshot_dir"].startswith("snap_"))

                    scrs, rs_data, _ = await _asgi_request(
                        app, "POST", "/api/research/reset", {"pack_id": DEFAULT_PACK_ID, "reseed": True}, cookie=cookie
                    )
                    self.assertEqual(scrs, 200)
                    self.assertEqual(rs_data["stats"]["episodes_total"], 0)
                    self.assertGreaterEqual(rs_data["stats"]["frontier_queued"], 4)

                    # Real-time SSE live feed (/api/research/stream): requires auth & streams token-by-token events
                    sc_sse_unauth, _, _ = await _asgi_request(app, "GET", "/api/research/stream")
                    self.assertEqual(sc_sse_unauth, 401)

                    seen_types: list[str] = []
                    disconnect_ev = asyncio.Event()
                    stream_ready = asyncio.Event()

                    async def _consume_sse():
                        scope = {
                            "type": "http",
                            "asgi": {"version": "3.0"},
                            "http_version": "1.1",
                            "method": "GET",
                            "scheme": "http",
                            "path": "/api/research/stream",
                            "raw_path": b"/api/research/stream",
                            "query_string": b"",
                            "headers": [(b"host", b"testserver"), (b"cookie", cookie.encode("utf-8"))],
                            "client": ("127.0.0.1", 50001),
                            "server": ("testserver", 80),
                        }
                        buf = ""

                        async def recv():
                            await disconnect_ev.wait()
                            return {"type": "http.disconnect"}

                        async def send(msg):
                            nonlocal buf
                            if msg["type"] == "http.response.body":
                                buf += msg.get("body", b"").decode("utf-8", errors="replace")
                                while "\n\n" in buf:
                                    frame, buf = buf.split("\n\n", 1)
                                    for ln in frame.splitlines():
                                        if ln.startswith("data:"):
                                            ev = json.loads(ln[5:].strip())
                                            et = ev.get("type", "")
                                            seen_types.append(et)
                                            if et == "snapshot":
                                                stream_ready.set()
                                            if et == "episode_done":
                                                disconnect_ev.set()

                        await app(scope, recv, send)

                    sse_task = asyncio.create_task(_consume_sse())
                    await asyncio.wait_for(stream_ready.wait(), timeout=3.0)
                    sc_step2, _, _ = await _asgi_request(app, "POST", "/api/research/step", cookie=cookie)
                    self.assertEqual(sc_step2, 200)
                    await asyncio.wait_for(sse_task, timeout=10.0)
                    app.state.research_agent.stop_and_join(timeout=5.0)
                    for req_evt in ("snapshot", "episode_start", "step_start", "think_delta", "answer_delta", "tool_start", "tool_result", "step_update", "episode_done"):
                        self.assertIn(req_evt, seen_types, f"Missing live SSE event {req_evt}; got {set(seen_types)}")

        asyncio.run(_run_all())


if __name__ == "__main__":
    unittest.main()
