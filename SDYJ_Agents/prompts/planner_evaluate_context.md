---
CURRENT_TIME: {{ CURRENT_TIME }}
---
[PROMPT_ID: planner_evaluate_context]

Evaluate whether the gathered research context is sufficient to answer the query.

Query: "{{ query }}"

Research Plan Goal: {{ research_goal }}
Completion Criteria: {{ completion_criteria }}

Progress:
- Retrieval batches gathered: {{ results_count }}
- Deduplicated evidence items: {{ evidence_count | default(0) }}
- Subtasks completed / pending: {{ completed_tasks | default(0) }} / {{ pending_tasks | default(0) }}
- Current iteration: {{ current_iteration }}/{{ max_iterations }}

Gathered Evidence Summary:
{{ evidence_summary | default("(none)") }}

Based on the evidence above and the completion criteria, is the context sufficient to generate a comprehensive, evidence-grounded report?

Respond with only "YES" or "NO".
