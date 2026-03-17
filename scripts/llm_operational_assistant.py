#!/usr/bin/env python3
"""
LLM Operational Assistant (Ollama) for interpreting guardrail sweep results.

Reads the sweep CSV (e.g., results/guardrail_sweep.csv), summarizes trade-offs,
and asks a local LLM (Ollama) to recommend an operating point (SLA target)
based on a natural language question.

Run from project root:
  set PYTHONPATH=src
  python scripts/llm_operational_assistant_ollama.py --csv results/guardrail_sweep.csv --model qwen2.5:14b-instruct --question "Pick best SLA target for harsh noise, minimize blocking while keeping SLA violations < 5%."

Requirements:
  - Ollama running locally (default http://localhost:11434)
"""

from __future__ import annotations
import argparse
import json
import textwrap
from typing import Dict, Any, List
import pandas as pd
import urllib.request


def load_and_summarize(csv_path: str) -> Dict[str, Any]:
    df = pd.read_csv(csv_path)

    # Normalize column names if needed
    # Expect columns like:
    # scenario, sla_target_ran, avg_blocked_total_gbps, pct_steps_any_ran_sla_viol, avg_reconfigs_per_step, guard_steps_with_any_intervention_pct
    required = [
        "scenario",
        "sla_target_ran",
        "avg_blocked_total_gbps",
        "pct_steps_any_ran_sla_viol",
        "avg_reconfigs_per_step",
        "guard_steps_with_any_intervention_pct",
    ]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"CSV missing required column: {c}. Found: {list(df.columns)}")

    scenarios = sorted(df["scenario"].unique().tolist())
    summary = {"scenarios": {}}

    for sc in scenarios:
        sub = df[df["scenario"] == sc].copy()
        sub = sub.sort_values("sla_target_ran")
        rows = []
        for _, r in sub.iterrows():
            rows.append({
                "sla_target_ran": float(r["sla_target_ran"]),
                "avg_blocked_total_gbps": float(r["avg_blocked_total_gbps"]),
                "pct_steps_any_ran_sla_viol": float(r["pct_steps_any_ran_sla_viol"]),
                "avg_reconfigs_per_step": float(r["avg_reconfigs_per_step"]),
                "guard_steps_with_any_intervention_pct": float(r["guard_steps_with_any_intervention_pct"]),
            })

        # Identify "Pareto-ish" points: minimal blocked under a SLA violation threshold ladder
        best_by_blocked = min(rows, key=lambda x: x["avg_blocked_total_gbps"])
        best_by_sla = min(rows, key=lambda x: x["pct_steps_any_ran_sla_viol"])

        summary["scenarios"][sc] = {
            "rows": rows,
            "best_by_blocked": best_by_blocked,
            "best_by_sla": best_by_sla,
        }

    return summary


def ollama_chat(model: str, prompt: str, host: str = "http://localhost:11434") -> str:
    """
    Call Ollama chat API. Returns assistant content string.
    """
    url = host.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a networking research assistant. Always return valid JSON only, no prose outside JSON."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    return out["message"]["content"]


def build_prompt(summary: Dict[str, Any], question: str) -> str:
    """
    Build a compact prompt with the sweep table (per scenario) and user question.
    Force strict JSON output schema.
    """
    compact = {
        "note": "Each scenario contains candidate SLA targets and resulting metrics. Lower avg_blocked is better. Lower pct_steps_any_ran_sla_viol is better. Lower reconfigs is better.",
        "scenarios": summary["scenarios"]
    }

    schema = {
        "recommended": {
            "scenario": "clean|mild|harsh|<other if present>",
            "sla_target_ran": 0.98,
            "rationale": "short explanation",
            "expected_tradeoffs": {
                "avg_blocked_total_gbps": "number",
                "pct_steps_any_ran_sla_viol": "number",
                "avg_reconfigs_per_step": "number",
                "guard_steps_with_any_intervention_pct": "number"
            }
        },
        "alternatives": [
            {
                "scenario": "same as recommended",
                "sla_target_ran": 0.97,
                "when_to_use": "one sentence"
            }
        ],
        "paper_paragraph": "A short paragraph (3-5 sentences) describing the result in academic tone.",
        "checks": {
            "json_valid": True
        }
    }

    prompt = f"""
You are given experimental sweep results of a Safe MARL controller with an LSTM predictor and a guardrail enforcing RAN SLA.
Answer the user's question by recommending an SLA target and scenario-specific operating point.

User question:
{question}

Sweep results (JSON):
{json.dumps(compact, indent=2)}

Return ONLY valid JSON matching this schema:
{json.dumps(schema, indent=2)}

Rules:
- Pick SLA target from provided rows only.
- Base recommendation on the metrics.
- Keep rationale concise.
- The paper_paragraph must be academic and mention robustness (noise) if relevant.
"""
    return textwrap.dedent(prompt).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/guardrail_sweep.csv")
    ap.add_argument("--model", default="qwen2.5:14b-instruct",
                    help="Ollama model name, e.g. qwen2.5:14b-instruct or llama3.1:8b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--question", required=True)
    args = ap.parse_args()

    summary = load_and_summarize(args.csv)
    prompt = build_prompt(summary, args.question)
    resp = ollama_chat(args.model, prompt, host=args.host)

    # Attempt to parse JSON; if parse fails, print raw and exit
    try:
        obj = json.loads(resp)
    except Exception:
        print("LLM returned non-JSON. Raw output below:\n")
        print(resp)
        raise SystemExit(1)

    print(json.dumps(obj, indent=2))


if __name__ == "__main__":
    main()