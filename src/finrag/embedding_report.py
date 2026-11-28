"""Markdown report formatting for offline embedding model evaluations (pure logic)."""

from typing import Any

from .evaluation import KS


def _scope_table(payload: dict[str, Any], scope: str, heading: str) -> list[str]:
    if scope not in payload["scopes"]:
        return []
    lines = [
        f"## {heading}",
        "",
        "| Model | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | Doc R@5 "
        "| W/T/L vs base | MRR diff (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in payload["models"]:
        pages = m["summary"][scope]["pages"]["all"]
        doc_r5 = m["summary"][scope]["documents"]["recall@5"]
        if m["is_baseline"]:
            wtl = "baseline"
            ci = "baseline"
        else:
            comp = m["vs_baseline"][scope]
            w = comp["wins_ties_losses"]
            b = comp["mrr_bootstrap"]
            wtl = f"{w['wins']}/{w['ties']}/{w['losses']}"
            ci = f"{b['diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]"
        cells = " | ".join(f"{pages[f'recall@{k}']:.3f}" for k in KS)
        lines.append(
            f"| `{m['model']}` | {cells} | {pages['mrr']:.3f} | {doc_r5:.3f} | {wtl} | {ci} |"
        )
    lines.append("")
    return lines


def _by_type_table(payload: dict[str, Any], scope: str) -> list[str]:
    if scope not in payload["scopes"] or not payload["models"]:
        return []
    qtypes = [k for k in payload["models"][0]["summary"][scope]["pages"] if k != "all"]
    if not qtypes:
        return []
    header = " | ".join(f"{t} R@5 / MRR" for t in qtypes)
    sep = "|---" + "|---:" * len(qtypes) + "|"
    lines = [
        f"## Breakdown by question type (`{scope}` scope, pages)",
        "",
        f"| Model | {header} |",
        sep,
    ]
    for m in payload["models"]:
        pages = m["summary"][scope]["pages"]
        cells = " | ".join(f"{pages[t]['recall@5']:.3f} / {pages[t]['mrr']:.3f}" for t in qtypes)
        lines.append(f"| `{m['model']}` | {cells} |")
    lines.append("")
    return lines


def _cost_table(payload: dict[str, Any]) -> list[str]:
    lines = [
        "## Model cost, truncation, and runtime",
        "",
        "| Model | Embedded on | Dim | Max tokens | Truncated chunks | Embed time (s) "
        "| Raw (MiB) | Est. total w/ HNSW (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in payload["models"]:
        t = m["truncation"]
        s = m["storage"]
        trunc_str = f"{t['truncated_chunks']} ({t['truncated_share']:.1%})"
        where = m.get("embedded_on", "CPU (Mac)")
        lines.append(
            f"| `{m['model']}` | {where} | {m['dimensions']} | {m['max_tokens']} | {trunc_str} | "
            f"{m['embedding_time_seconds']:.1f} | {s['raw_vector_mib']:.2f} | "
            f"{s['estimated_total_mib']:.2f} |"
        )
    lines.append("")
    return lines


def _method_notes() -> list[str]:
    return [
        "## Method notes",
        "",
        "- **Chunk text**: `chunks.context + '\\n' + chunks.text`, "
        "matching `finrag.ingest.ChunkRow`.",
        "- **Prefixes and prompts**: fixed before running any candidate. "
        "`Qwen/Qwen3-Embedding-0.6B` uses its documented generic query instruction "
        "(`Instruct: Given a web search query, retrieve relevant passages that answer the "
        "query\\nQuery:`) on queries only (never on passages, not tuned for finance). "
        "`google/embeddinggemma-2` uses its built-in query and document prompts at full 768 "
        "dimensions. `nomic-ai/nomic-embed-text-v1.5` uses `search_query: ` / "
        "`search_document: `; `snowflake/snowflake-arctic-embed-m` and "
        "`mixedbread-ai/mxbai-embed-large-v1` use "
        "`Represent this sentence for searching relevant passages: ` on queries. BGE v1.5 models "
        "(in the main table) and `all-MiniLM-L6-v2` run without a query prefix because the "
        "production code (`finrag.embed.embed_query`, `fastembed==0.9.1`) adds none.",
        "- **Scopes**: `corpus` (no filters, uses no labels), `parsed` (`finrag.query_filters`, "
        "uses no labels), `oracle` (FinanceBench company + document year; **uses labels**, "
        "upper bound only and not a basis for design decisions).",
        "- **Storage estimate**: raw vectors `chunks * dims * 4` bytes (float32) plus `1.5x` raw "
        "for a pgvector HNSW (`m=16`) index (`2.5x` raw total). On this corpus at 384d, the actual "
        "`chunks_embedding` HNSW index measures `17.04 MiB` (`1.33x` the `12.77 MiB` raw vectors).",
        "",
    ]


def _validation_section(payload: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    val = payload.get("baseline_validation")
    gpu_val = payload.get("gpu_validation")
    if not val and not gpu_val:
        return lines
    lines.extend(["## Validation", ""])
    if val:
        lines.append(
            f"- **Offline CPU baseline vs DB (`{val['reference_file']}`)**: "
            f"`{payload['baseline_model']}` reproduced `parsed` / `vector` / pages with max "
            f"absolute diff `{val['max_abs_diff']:.4f}` "
            f"(**{'PASS' if val['passed'] else 'FAIL'}**)."
        )
    if gpu_val:
        lines.append(
            f"- **Colab GPU vs local CPU (`{payload['baseline_model']}`)**: "
            f"max absolute diff `{gpu_val['max_abs_diff']:.4f}` "
            f"(tolerance `{gpu_val['tolerance']:.2f}`, "
            f"**{'PASS' if gpu_val['passed'] else 'FAIL'}**); "
            f"first-hit rank differed on `{gpu_val['differing_rank_count']}/"
            f"{gpu_val['total_questions']}` questions."
        )
    lines.append("")
    return lines


def _caveats() -> list[str]:
    return [
        "## Caveats",
        "",
        "- **Small sample (n = 39)**: wide bootstrap confidence intervals; differences whose "
        "95% CI includes 0 are not statistically reliable.",
        "- **Chunk size tuned for 512 tokens**: chunks were built with a 350-token cap under "
        "`BAAI/bge-small-en-v1.5`'s tokenizer, so long-context models (Nomic, Qwen3, "
        "EmbeddingGemma 2) do not benefit from larger chunks here, while 256-token models "
        "truncate chunks.",
        "- **Asymmetric prefix comparison in main table**: `snowflake/snowflake-arctic-embed-m`, "
        "`mixedbread-ai/mxbai-embed-large-v1`, and `nomic-ai/nomic-embed-text-v1.5` use their "
        "recommended query prefixes, while the BGE v1.5 models in the main table do not use "
        "BGE's recommended query instruction (because `finrag.embed.embed_query` adds none).",
        "- **Alias list**: `parsed` uses `finrag.query_filters` whose alias list includes "
        "`AMEX` and `JPM` added after reading the questions (ADR 0009).",
        "- **No production change**: this evaluation is offline; changing the production model "
        "requires a new ADR and updating `sql/schema.sql`, `EMBED_DIM`, and all stored chunks.",
        "",
    ]


def _variant_table(payload: dict[str, Any]) -> list[str]:
    variants = payload.get("post_hoc_variants")
    if not variants or "parsed" not in payload["scopes"]:
        return []
    lines = [
        "## Post-hoc extra variants: BGE with query instruction (`parsed` scope, pages)",
        "",
        f"> **Post-hoc warning**: {variants['note']} Prefix "
        "`Represent this sentence for searching relevant passages: ` applied to queries only; "
        "passage vectors are reused unchanged. Paired comparison is against the same model "
        "without the query instruction.",
        "",
        "| Variant | R@1 | R@5 | R@20 | MRR | W/T/L vs uninstructed "
        "| MRR diff vs uninstructed (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in variants["models"]:
        pages = v["summary"]["parsed"]["pages"]["all"]
        comp = v["vs_uninstructed"]["parsed"]
        w = comp["wins_ties_losses"]
        b = comp["mrr_bootstrap"]
        wtl = f"{w['wins']}/{w['ties']}/{w['losses']}"
        ci = f"{b['diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]"
        lines.append(
            f"| `{v['model']}` | {pages['recall@1']:.3f} | {pages['recall@5']:.3f} | "
            f"{pages['recall@20']:.3f} | {pages['mrr']:.3f} | {wtl} | {ci} |"
        )
    lines.append("")
    return lines


def _latency_table(payload: dict[str, Any]) -> list[str]:
    lat = payload.get("cpu_query_latency")
    if not lat:
        return []
    libs = ", ".join(f"{k}=={v}" for k, v in sorted(lat["library_versions"].items()))
    lines = [
        "## Local Mac CPU query latency (single-query, sorted by model name)",
        "",
        f"Measured on `{lat['cpu_model']}` ({lat['core_count']} cores, `{lat['platform']}`, "
        f"Python {lat['python_version']}), {lat['measured_queries']} single queries after "
        f"{lat['warmup_queries']} warm-up queries, one isolated subprocess per model. "
        f"Libraries: `{libs}`.",
        "",
        "| Model | Load (s) | Peak RSS (MiB) | Median (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in sorted(lat["models"], key=lambda item: str(item["model"])):
        lines.append(
            f"| `{m['model']}` | {m['load_time_seconds']:.2f} | {m['peak_rss_mib']:.1f} | "
            f"{m['median_ms']:.2f} | {m['p95_ms']:.2f} |"
        )
    lines.append("")
    return lines


def format_report_markdown(payload: dict[str, Any]) -> str:
    """Render a concise Markdown summary report from an embedding evaluation payload."""
    lines = [
        f"# Embedding Model Evaluation ({payload['date_utc']})",
        "",
        f"Offline comparison of {len(payload['models'])} embedding models on "
        f"{payload['questions']} FinanceBench subset questions over {payload['chunks']} cached "
        "chunks (exact cosine similarity in numpy, no database writes).",
        "",
    ]
    lines.extend(_method_notes())
    lines.extend(_validation_section(payload))
    lines.extend(_scope_table(payload, "parsed", "Summary: `parsed` scope (leakage-free, primary)"))
    lines.extend(_by_type_table(payload, "parsed"))
    lines.extend(_variant_table(payload))
    lines.extend(
        _scope_table(payload, "corpus", "Summary: `corpus` scope (leakage-free, unfiltered)")
    )
    lines.extend(
        _scope_table(payload, "oracle", "Summary: `oracle` scope (USES LABELS — upper bound only)")
    )
    lines.extend(_cost_table(payload))
    lines.extend(_latency_table(payload))
    if payload["skipped_models"]:
        lines.extend(["## Skipped models", ""])
        for item in payload["skipped_models"]:
            lines.append(f"- `{item['model']}`: {item['reason']}")
        lines.append("")
    lines.extend(_caveats())
    return "\n".join(lines)
