#!/usr/bin/env python3
"""Headless CLI runner for the SixEyes 9B5.1 Autonomous Research & Specialization Loop.

Reuses the exact same SixEyesEngine, OnlineRLManager, ResearchDB, tools, and verifiers
as the FastAPI webapp so online weights and research findings stay 100% compatible.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings
from app.engine import create_engine
from app.research_agent import AutonomousResearchAgent, ResearchConfig
from app.research_db import ResearchDB
from app.research_seeds import DEFAULT_PACK_ID, SPECIALIZED_SEED_PACKS
from app.research_tools import VALID_SOURCES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sixeyes.research_cli")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SixEyes 9B5.1 autonomous research & continual RL loop.")
    parser.add_argument(
        "--pack",
        default=None,
        choices=sorted(SPECIALIZED_SEED_PACKS.keys()),
        help=f"Specialized field seed pack (default: {DEFAULT_PACK_ID})",
    )
    parser.add_argument(
        "--sources",
        default=None,
        help=f"Comma-separated enabled sources from: {','.join(VALID_SOURCES)}",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of autonomous research episodes to run (0 = continuous until Ctrl-C)",
    )
    parser.add_argument(
        "--pause-sec",
        type=float,
        default=1.0,
        help="Cooldown seconds between episodes",
    )
    parser.add_argument(
        "--seed",
        action="append",
        default=[],
        help="Add one or more custom specialized research questions to the frontier",
    )
    parser.add_argument(
        "--watchdog-every",
        type=int,
        default=None,
        help="Run Coherence Watchdog anchor check every N episodes (0 = off)",
    )
    parser.add_argument(
        "--persist-config",
        action="store_true",
        help="Persist CLI flag overrides into research.db (default: in-memory only so webapp settings stay untouched)",
    )
    parser.add_argument(
        "--export-json",
        default="",
        help="Optional path to write the exported research notebook JSON upon exit",
    )
    args = parser.parse_args()

    settings = load_settings()
    settings.research_db_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = settings.research_db_path.with_suffix(".cli.lock")
    lock_fd = None
    if os.name == "posix":
        import fcntl

        lock_fd = open(lock_file, "w", encoding="utf-8")
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.error("Another SixEyes CLI research process already holds %s. Exiting.", lock_file)
            lock_fd.close()
            return 1

    try:
        engine = create_engine(settings)
        logger.info("Loading SixEyes engine (mock=%s)...", settings.mock_model)
        engine.load()

        db = ResearchDB(settings.research_db_path)
        agent = AutonomousResearchAgent(
            engine=engine,
            db=db,
            local_docs_dir=settings.research_local_docs_dir,
            initial_config=ResearchConfig(active_pack=settings.default_research_pack),
            persist_initial_config=args.persist_config,
        )

        cfg_updates: dict[str, object] = {"pause_between_episodes_sec": args.pause_sec}
        if args.pack:
            cfg_updates["active_pack"] = args.pack
        if args.sources:
            cfg_updates["enabled_sources"] = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
        if args.watchdog_every is not None:
            cfg_updates["watchdog_every"] = args.watchdog_every
        agent.update_config(cfg_updates, persist=args.persist_config)

        for q in args.seed:
            try:
                agent.add_seed_question(q)
                logger.info("Added custom seed question: %s", q)
            except ValueError as exc:
                logger.warning("Skipped seed (%s): %s", q, exc)

        stop_requested = False

        def _sig_handler(_signum, _frame):
            nonlocal stop_requested
            stop_requested = True
            # Strictly lock-free inside POSIX signal handler (no logging, no threading.Lock)
            agent.request_stop_lockfree()

        signal.signal(signal.SIGINT, _sig_handler)
        signal.signal(signal.SIGTERM, _sig_handler)

        ran = 0
        while not stop_requested:
            if args.episodes > 0 and ran >= args.episodes:
                break
            ep = agent.run_one_episode()
            if ep is None:
                logger.info("Research frontier exhausted for pack %s.", agent.cfg.active_pack)
                break
            if ep.get("status") == "cancelled":
                break
            ran += 1
            s2 = ep.get("step2") or {}
            ol = ep.get("online") or {}
            logger.info(
                "Episode #%d [%s] tool=%s r_ext=%.3f r_da=%.3f r_5ht=%.3f | %s",
                ran,
                ep.get("status"),
                (ep.get("tool") or {}).get("source", "?"),
                float(s2.get("r_ext", 0.0)),
                float(ol.get("r_da", 0.0)),
                float(ol.get("r_5ht", 0.0)),
                (s2.get("direct_result") or "")[:140],
            )
            if args.pause_sec > 0 and not stop_requested and (args.episodes == 0 or ran < args.episodes):
                end_t = time.monotonic() + float(args.pause_sec)
                while not stop_requested and time.monotonic() < end_t:
                    time.sleep(min(0.2, max(0.0, end_t - time.monotonic())))

        # Persist any unsaved online steps cleanly on exit
        try:
            ol_tel = (engine.get_online_state().get("telemetry")) or {}
            if int(ol_tel.get("unsaved_steps", 0)) > 0:
                engine.save_online_weights(tag="cli_exit", healthy=False)
                logger.info("Saved %d unsaved online step(s) on exit.", int(ol_tel["unsaved_steps"]))
        except Exception as exc:
            logger.warning("Could not save online weights on exit: %s", exc)

        if args.export_json:
            out_path = Path(args.export_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(db.export_notebook(pack_id=agent.cfg.active_pack), indent=2), encoding="utf-8")
            logger.info("Exported research notebook to %s", out_path)

        return 0
    finally:
        if lock_fd is not None:
            try:
                lock_fd.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
