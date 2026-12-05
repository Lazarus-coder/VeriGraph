# Offline Deterministic Guardrail Benchmark (Ablation)

> **Benchmark Kind:** `offline_deterministic_guardrail_benchmark`  
> **Mode:** `offline` | **Provider:** `fake` | **Model:** `fake-eval-llm` | **Scenarios:** `6`  
> **Generated:** `2026-12-05T15:59:24`

**Scope Note:** Offline mode uses deterministic canned LLM responses (including deliberate fabricated citation IDs [E99]/[E42] and injected tool/LLM faults) over fixed multi-source fixtures. It benchmarks engineering guardrails (URL deduplication, citation validation, fault degradation, trace completeness) — NOT real LLM reasoning quality. Run with --live to evaluate a real model.

## Aggregate Comparison

| Configuration | Overall Score | Citation Validity | Invalid IDs Surviving | Body Citation Coverage | Grounded Key Findings | Trace Completeness | Avg Evidence Items | Avg Latency (ms) | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-Pass Baseline (Unverified) | 0.6830 | 47.14% | 16 | 91.67% | 0.00% | 80.00% | 2.67 | 0.0 | N/A (offline) |
| Multi-Agent (No Dedup / No Citation Guard) | 0.9121 | 82.47% | 18 | 85.00% | 95.83% | 100.00% | 4.00 | 5.5 | N/A (offline) |
| VeriGraph Full (Dedup + Citation Guard + Retry) | 0.9465 | 100.00% | 0 | 93.33% | 95.83% | 100.00% | 3.50 | 5.2 | N/A (offline) |

## Per-Scenario Breakdown (`verigraph_full` vs `multi_agent_unguarded`)

| Scenario | Single-Pass Score | Unguarded Multi-Agent Score (Invalid IDs) | VeriGraph Full Score (Invalid IDs) | Full Evidence Count (Dedup) | Unguarded Evidence Count (No Dedup) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `agent_reliability_hard` | 0.6342 | 0.8620 (2) | 0.8956 (0) | 5 | 6 |
| `tool_failure_recovery_hard` | 0.6017 | 0.9670 (2) | 0.9818 (0) | 3 | 3 |
| `mcp_rag_ops_hard` | 0.7267 | 0.9705 (2) | 0.9828 (0) | 3 | 3 |
| `llm_failure_recovery_hard` | 0.6692 | 0.8470 (4) | 0.8786 (0) | 2 | 2 |
| `multi_agent_architecture_tradeoffs` | 0.7367 | 0.9195 (2) | 0.9684 (0) | 4 | 5 |
| `citation_hallucination_stress` | 0.7295 | 0.9068 (6) | 0.9718 (0) | 4 | 5 |

## Reproduce

```bash
# Offline deterministic guardrail benchmark (0 API keys)
python main.py benchmark ablation

# Live LLM ablation (requires configured provider API key in .env)
python main.py benchmark ablation --live --provider deepseek --model deepseek-v4-flash
```
