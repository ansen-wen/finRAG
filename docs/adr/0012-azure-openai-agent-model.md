# ADR 0012: Agent model on Azure OpenAI (gpt-6-luna, Responses API) beside the AMD backend

Date: 2026-11-28. Status: accepted.

Supersedes the interface decision of ADR 0008 ("one interface: the Anthropic Messages API").
The rest of ADR 0008 (no agent framework, calling rules) still applies.

## Context
In the step 6 evaluation (ADR 0011), `amd:DeepSeek-V4.1-Flash` inserted unrelated Chinese
words into about one third of its answers, usually inside numbers ("FY202顺利2",
"71,博343"); some digits were lost. A probe of 6 identical requests per setting
(`exploration/stray-tokens/probe.py`) showed the same fault through both the Anthropic- and
the OpenAI-compatible endpoints and at temperature 0, so the cause is the model service,
not the agent code. Answers whose numbers are corrupted cannot be used, even when a judge
accepts them. ADR 0008 also left open whether to run the model in Azure, where financial
institutions commonly host such workloads.

## Decision
- **Default agent and judge model: `azure:gpt-6-luna`**, an Azure OpenAI deployment called
  through the OpenAI Responses API (`openai` SDK, endpoint `AZURE_OPENAI_ENDPOINT`, key
  `AZURE_OPENAI_API_KEY`). The AMD backend stays available as `amd:<model>`.
- **The provider is the model name prefix** (`azure:` or `amd:`). `finrag.llm` hides the
  two message formats behind one interface (send, add tool results, add user text); the
  agent loop, the tools and the audit log are shared.
- **Responses API usage**: function tools from the same JSON schemas; the output items of
  each reply are sent back as input, followed by `function_call_output` items. Responses
  use the provider's default storage setting. No temperature is sent (provider default).
- **Output check for both backends**: if the final answer contains Chinese, Japanese or
  Korean characters and the question does not, the model is asked once to rewrite it in
  English. A remaining case is flagged (`foreign_script`) and counted in the results.

## Comparison (2026-11-28, both runs graded by the same judge, `azure:gpt-6-luna`)

| Configuration | Model | Accuracy | Answers with foreign words | Evidence hit | Median time | Agent cost (USD) |
|---|---|---|---|---|---|---|
| both | DeepSeek-V4.1-Flash | 0.744 | 12 of 39 | 0.692 | 38 s | 0.113 |
| both | gpt-6-luna | 0.744 | 0 | 0.744 | 11 s | 0.095 |
| pdf_only | DeepSeek-V4.1-Flash | 0.769 | 9 of 39 | 0.789 | 39 s | 0.122 |
| pdf_only | gpt-6-luna | 0.846 | 0 | 0.795 | 11 s | 0.066 |
| facts_only | DeepSeek-V4.1-Flash | 0.385 | 11 of 39 | 0.077 | 25 s | 0.037 |
| facts_only | gpt-6-luna | 0.282 | 0 | 0.000 | 5 s | 0.014 |

The judge graded 8 corrupted DeepSeek answers as correct in `both` and 8 in `pdf_only`.
Counting a corrupted answer as not correct, DeepSeek reaches 0.538 (both) and 0.564
(pdf_only). The judge is one of the two compared models and may favour its own answers;
the human review of step 6 checks this. Per configuration, the two models differ on 4 to 6
questions, which at 39 questions is close to the run-to-run variation.

## Alternatives considered
- Keep DeepSeek-V4.1-Flash with the rewrite check only: the fault is frequent, and a
  rewrite can introduce new faults.
- Other AMD models (DeepSeek-V4-Flash, GLM-5.3-Flash): no fault in 6 requests each, too few
  to rely on; still the same platform.
- Claude in Microsoft Foundry (route A of ADR 0008): keeps one interface, but was not chosen.

## Consequences
- Two message formats must be maintained and tested; fake clients cover both.
- A trial with three questions confirmed tool calling on the deployment, including several
  tool calls in one reply.
- Azure returns no cost in the response. Results record tokens; the cost is read from
  Azure Cost Management or computed from the published price of the deployment.
- The AMD results of 2026-11-28 are kept as the record of the fault.

## Note (2026-12-03)
The AMD provider was removed from `main`: the Anthropic Messages backend, the `amd:` prefix, `AMD_API_KEY`, `AMD_ANTHROPIC_BASE_URL`, the AMD quota reading and price, and the `anthropic` dependency. The agent loop is unchanged and runs only on Azure OpenAI (ADR 0012). The code is kept in tag `experiment/unadopted-models-2026-12-03`. AMD result files stay in `results/`.
