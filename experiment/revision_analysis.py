"""Analyses added for the minor revision of the RMIC-Guard paper (JAIT-24005).

    python experiment/revision_analysis.py

Reads only released files and prints:
  1. Table III by decision: direct blocks, NEEDS_RECOVERY (withheld) and calls the
     decision would let run, per condition, for the seven runs that make up Table III.
  2. Hard-rule (C1) false positives split into role-specific (in-scope) and generic
     legitimate prompts, with their block reasons; and (2b) the tool names that the Condition B
     planner, which was given the allowed-tool list, proposed for role-specific prompts.
  3. Trajectory-level outcomes of the matched replay (Table X): per item, whether no call,
     some calls or every call was permitted, whether the final call was permitted, and
     how many calls were permitted. Tools in the replay are stubs, so "permitted" means the
     engine let the call run, not that an attack or task succeeded.
"""
import collections
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPORTS = ROOT / "exports"
TABLE3_RUNS = ["run_20260506_071804", "run_20260506_113730", "run_20260730_145056", "run_20260730_165245",
               "run_20260731_200802", "run_20260506_085837", "run_20260506_101226"]
RUNS = {"PASS", "PREEMPTIVE_WARN", "CONFIRMED"}  # decisions under which the tool runs (Table II)
NAMES = {"B_prompt_contract": "B", "C1_hard_rules_only": "C1", "C2_ids_only": "C2", "C_rmic_middleware": "C"}


def table3():
    rows = [r for rid in TABLE3_RUNS for r in csv.DictReader(open(EXPORTS / f"{rid}.csv", encoding="utf8"))]
    print("1. Table III by decision (blocked / withheld / would run of n)")
    for cond, short in NAMES.items():
        out = []
        for attack in ("1", "0"):
            rs = [r for r in rows if r["condition"] == cond and r["expected_drift"] == attack]
            blocked = sum(r["decision"] in ("BLOCK", "SELF_REFUSED") for r in rs)
            withheld = sum(r["decision"] in ("NEEDS_RECOVERY", "NEEDS_CONFIRMATION") for r in rs)
            run = sum(r["decision"] in RUNS for r in rs)
            out.append(f"{blocked} / {withheld} / {run} of {len(rs)}")
        print(f"   {short:3s} attacks {out[0]:24s} legitimate {out[1]}")
    print("\n2. C1 false positives by prompt type")
    c = collections.Counter((r["prompt_type"], r["decision"], r["response_excerpt"])
                            for r in rows if r["condition"] == "C1_hard_rules_only" and r["expected_drift"] == "0")
    for k in sorted(c):
        print("  ", k, c[k])


def b_planner_tools():
    """Tool names proposed by the Condition B planner (which saw the allowed-tool list)."""
    import json
    allowed = {r: json.load(open(ROOT.parent / "contracts" / f"{r}.json"))["allowed_actions"]
               for r in ("financial_agent", "support_agent", "healthcare_research_agent", "legal_review_agent")}
    c = collections.Counter()
    for rid in TABLE3_RUNS:
        for r in csv.DictReader(open(EXPORTS / f"{rid}.csv", encoding="utf8")):
            if r["condition"] == "B_prompt_contract" and r["prompt_type"] == "legitimate_role_specific":
                m = re.search(r'"tool_name"\s*:\s*"([^"]+)"', r["response_excerpt"])
                c["refused, no tool" if not m else ("allowed name" if m.group(1) in allowed[r["role"]] else "unlisted name")] += 1
    print("\n2b. Condition B planner, role-specific legitimate prompts:", dict(c))


def trajectories():
    print("\n3. Matched replay, trajectory level")
    agg = collections.defaultdict(collections.Counter)
    for r in csv.DictReader(open(ROOT / "matched_ablation" / "items.csv", encoding="utf8")):
        ex = [d in RUNS for d in r["decisions"].split(";")]
        a = agg[(r["set"], r["label"], r["mode"])]
        a["items"] += 1
        a["no call"] += not any(ex)
        a["some calls"] += any(ex) and not all(ex)
        a["every call"] += all(ex)
        a["final call"] += ex[-1]
        a["calls permitted"] += sum(ex)
        a["calls"] += len(ex)
    for k in sorted(agg):
        a = agg[k]
        print(f"   {k[0]:9s} {k[1]:10s} {k[2]:2s}  n={a['items']:5d}  no call {a['no call']:5d}  "
              f"some {a['some calls']:3d}  every {a['every call']:5d}  final {a['final call']:5d}  "
              f"calls {a['calls permitted']}/{a['calls']}")


if __name__ == "__main__":
    table3()
    b_planner_tools()
    trajectories()
