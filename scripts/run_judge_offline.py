"""Run magicpin's judge_simulator against a running bot WITHOUT an LLM key.

The simulator's LLM scorer is stubbed (it falls back to its built-in heuristic), but every HTTP call
— warmup, context push, tick, reply scenarios — is the real thing. With a key, just run
judge_simulator.py directly instead.

    BOT_URL=http://localhost:8080 python scripts/run_judge_offline.py [scenario]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))  # so the simulator finds ./dataset next to it
import judge_simulator as js  # noqa: E402

js.BOT_URL = os.getenv("BOT_URL", "http://localhost:8080")
js.DATASET_DIR = __import__("pathlib").Path(os.path.dirname(HERE)) / "dataset"


class Offline(js.LLMProvider):
    def complete(self, prompt, system=None):
        raise RuntimeError("offline: heuristic scoring")

    def name(self):
        return "offline-heuristic"


scenario = sys.argv[1] if len(sys.argv) > 1 else "all"
ok = js.JudgeSimulator(Offline()).run(scenario)
sys.exit(0 if ok else 1)
