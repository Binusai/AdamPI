"""Local FAISS RAG Engine and Cache-Aware Tool Schema Pruning Registry."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import faiss
import numpy as np
from pydantic import BaseModel, Field

from backend.core.embedder import EMBEDDING_DIM, SharedEmbedder
from backend.core.ir_schema import CachePrediction
from backend.core.provider_adapter import (
    _canonical_tool_block,
    estimate_tokens,
    solve_cache_boundary,
)
from backend.core.semantic_cache import extract_constrained_slots

DEFAULT_KB_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"
)


class RetrievedChunk(BaseModel):
    """Single retrieved policy/knowledge chunk with similarity score."""

    chunk_id: str
    title: str
    category: str
    content: str
    entities: list[str] = Field(default_factory=list)
    score: float
    token_estimate: int


class RAGRetrievalResult(BaseModel):
    """Structured result returned by LocalRAGEngine.retrieve."""

    chunks: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float = 0.0


class ToolPruningResult(BaseModel):
    """Output of semantic tool-schema selection and token savings measurement."""

    all_tools: list[dict[str, Any]]
    pruned_tools: list[dict[str, Any]]
    selected_tool_names: list[str]
    all_tools_tokens: int
    pruned_tools_tokens: int
    token_reduction_pct: float


class LocalRAGEngine:
    """In-memory FAISS vector index over the Enterprise FinTech & Cloud Ops KB."""

    def __init__(
        self,
        kb_path: Optional[Path | str] = None,
        embedder: Optional[SharedEmbedder] = None,
    ) -> None:
        self.kb_path = Path(kb_path) if kb_path else DEFAULT_KB_PATH
        self.embedder = embedder or SharedEmbedder.get_instance()
        self.documents: list[dict[str, Any]] = []
        self.static_domain_reference: str = ""
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self._load_and_index()

    def _load_and_index(self) -> None:
        raw = json.loads(self.kb_path.read_text(encoding="utf-8"))
        self.documents = list(raw.get("documents", []))
        self.static_domain_reference = str(raw.get("static_domain_reference", ""))
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        if self.documents:
            corpus = [
                f"{doc['title']}. {' '.join(doc.get('entities', []))}. {doc['content']}"
                for doc in self.documents
            ]
            vecs = self.embedder.encode(corpus)
            self.index.add(vecs)

    def get_static_domain_reference(self) -> str:
        return self.static_domain_reference

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.25,
    ) -> RAGRetrievalResult:
        """Retrieve top-k relevant policy/data chunks above min_score."""
        started = time.perf_counter()
        if not self.documents or not query.strip():
            return RAGRetrievalResult(
                chunks=[],
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )

        vec = self.embedder.encode([query])
        candidate_k = min(len(self.documents), max(top_k * 3, 8))
        scores, indices = self.index.search(vec, candidate_k)

        query_slots = extract_constrained_slots(query)
        target_terms = query_slots.entities | query_slots.dates_periods

        ranked: list[tuple[float, dict[str, Any]]] = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            base_score = float(np.clip(raw_score, -1.0, 1.0))
            if base_score < min_score:
                continue
            doc = self.documents[int(idx)]
            doc_text_lower = (
                f"{doc['title']} {' '.join(doc.get('entities', []))} {doc['content']}"
            ).lower()
            slot_matches = sum(1 for term in target_terms if term in doc_text_lower)
            reranked_score = base_score + (0.15 * slot_matches)
            ranked.append((reranked_score, doc))

        ranked.sort(key=lambda item: item[0], reverse=True)
        chunks: list[RetrievedChunk] = []
        for final_score, doc in ranked[:top_k]:
            chunks.append(
                RetrievedChunk(
                    chunk_id=doc["id"],
                    title=doc["title"],
                    category=doc.get("category", "general"),
                    content=doc["content"],
                    entities=list(doc.get("entities", [])),
                    score=round(min(1.0, final_score), 4),
                    token_estimate=estimate_tokens(doc["content"]),
                )
            )

        return RAGRetrievalResult(
            chunks=chunks,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )

    def add_document(
        self,
        title: str,
        content: str,
        category: str = "custom",
        entities: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Dynamically index a user-provided document into the local FAISS RAG store."""
        clean_title = title.strip()
        clean_content = content.strip()
        if not clean_title or not clean_content:
            raise ValueError("Document title and content must be non-empty.")

        doc_id = f"custom-{len(self.documents) + 1:03d}"
        doc = {
            "id": doc_id,
            "title": clean_title,
            "category": category.strip() or "custom",
            "content": clean_content,
            "entities": list(entities or []),
        }
        self.documents.append(doc)
        corpus_entry = f"{doc['title']}. {' '.join(doc['entities'])}. {doc['content']}"
        vec = self.embedder.encode([corpus_entry])
        self.index.add(vec)
        return doc


def _build_enterprise_tools() -> list[dict[str, Any]]:
    """12 realistic Enterprise FinTech & Cloud Ops tool schemas."""
    return [
        {
            "name": "check_sla_credit",
            "description": (
                "Compute monthly Cloud SLA uptime penalty credit percentage and eligible "
                "USD refund based on Standard, Enterprise, or Sovereign tier and observed availability."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "enum": ["standard", "enterprise", "sovereign"]},
                    "observed_uptime_pct": {"type": "number", "description": "Monthly uptime percentage 0-100"},
                    "monthly_compute_spend_usd": {"type": "number"},
                    "incident_region": {"type": "string"},
                },
                "required": ["tier", "observed_uptime_pct", "monthly_compute_spend_usd"],
            },
        },
        {
            "name": "get_regional_limit",
            "description": (
                "Retrieve per-transaction and daily regulatory settlement limits for Mumbai, "
                "Bengaluru, Delhi NCR, Singapore, or London payment rails (UPI, IMPS, RTGS, FAST, FPS)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city_hub": {"type": "string", "enum": ["mumbai", "bengaluru", "delhi", "singapore", "london"]},
                    "payment_rail": {"type": "string", "enum": ["upi", "imps", "neft", "rtgs", "fast", "fps"]},
                    "merchant_tier": {"type": "string", "enum": ["starter", "growth", "enterprise"]},
                },
                "required": ["city_hub", "payment_rail"],
            },
        },
        {
            "name": "calculate_tax_withholding",
            "description": (
                "Calculate cross-border B2B TDS/WHT withholding tax rate and net settlement "
                "amount factoring Form 10F and Tax Residency Certificate (TRC) status."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "gross_amount_usd": {"type": "number"},
                    "source_country": {"type": "string"},
                    "has_valid_trc_and_10f": {"type": "boolean"},
                    "treaty_rate_pct": {"type": "number"},
                },
                "required": ["gross_amount_usd", "source_country", "has_valid_trc_and_10f"],
            },
        },
        {
            "name": "lookup_invoice",
            "description": (
                "Fetch itemized merchant billing statement, MDR card processing fee breakdown, "
                "and FX spread charges for a billing cycle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "merchant_id": {"type": "string"},
                    "invoice_id": {"type": "string"},
                    "billing_month": {"type": "string", "description": "YYYY-MM format"},
                    "include_fx_breakdown": {"type": "boolean"},
                },
                "required": ["merchant_id", "billing_month"],
            },
        },
        {
            "name": "verify_kyc_tier",
            "description": (
                "Inspect merchant KYB/KYC Tier 1, Tier 2, or Institutional Tier 3 verification "
                "status, UBO disclosures, and sanctions screening clearance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "requested_tier": {"type": "integer", "enum": [1, 2, 3]},
                    "jurisdiction": {"type": "string"},
                    "check_ofac_watchlists": {"type": "boolean"},
                },
                "required": ["entity_id", "requested_tier"],
            },
        },
        {
            "name": "audit_pci_compliance",
            "description": (
                "Verify PCI-DSS v4.0 Level-1 HSM vault tokenization status, PAN isolation "
                "compliance, and Security Add-On entitlement for a tenant plan."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tenant_id": {"type": "string"},
                    "subscription_plan": {"type": "string", "enum": ["starter", "growth", "enterprise", "sovereign"]},
                    "hsm_vault_enabled": {"type": "boolean"},
                },
                "required": ["tenant_id", "subscription_plan"],
            },
        },
        {
            "name": "fetch_quarterly_metrics",
            "description": (
                "Retrieve audited Q1 2026, Q2 2026, or Q3 2026 consolidated platform revenue, "
                "gross processing volume, AI inference spend, and gross margin figures."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "quarter": {"type": "string", "enum": ["Q1", "Q2", "Q3"]},
                    "fiscal_year": {"type": "integer"},
                    "include_inference_cost_delta": {"type": "boolean"},
                },
                "required": ["quarter", "fiscal_year"],
            },
        },
        {
            "name": "estimate_fx_spread",
            "description": (
                "Compute cross-border currency conversion spread (0.85%) and net settlement "
                "across INR, SGD, GBP, and USD treasury corridors."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source_currency": {"type": "string"},
                    "target_currency": {"type": "string"},
                    "amount": {"type": "number"},
                    "corridor_tier": {"type": "string"},
                },
                "required": ["source_currency", "target_currency", "amount"],
            },
        },
        {
            "name": "escalate_chargeback",
            "description": (
                "Check merchant monthly chargeback ratio against the 0.65% Enhanced Risk "
                "Monitoring threshold and escalate disputes above $25,000 to Compliance Counsel."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "merchant_id": {"type": "string"},
                    "disputed_amount_usd": {"type": "number"},
                    "card_network": {"type": "string", "enum": ["visa", "mastercard"]},
                    "monthly_chargeback_ratio_pct": {"type": "number"},
                },
                "required": ["merchant_id", "disputed_amount_usd", "card_network"],
            },
        },
        {
            "name": "check_rbi_localization",
            "description": (
                "Validate RBI domestic data residency and 10-year statutory retention compliance "
                "for Indian payment hubs (Mumbai, Bengaluru, Delhi)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "hub_city": {"type": "string"},
                    "storage_region": {"type": "string"},
                    "retention_years": {"type": "integer"},
                },
                "required": ["hub_city", "storage_region"],
            },
        },
        {
            "name": "issue_prorated_refund",
            "description": (
                "Evaluate annual SaaS subscription cancellation eligibility (7-day full refund "
                "under 1,000 calls vs. 8-30 day prorated credit) and compute refund value."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subscription_id": {"type": "string"},
                    "days_since_activation": {"type": "integer"},
                    "api_calls_consumed": {"type": "integer"},
                    "annual_contract_value_usd": {"type": "number"},
                },
                "required": ["subscription_id", "days_since_activation", "annual_contract_value_usd"],
            },
        },
        {
            "name": "query_api_rate_limit",
            "description": (
                "Inspect REST API RPM quota, burst bucket size, payload limit, and HTTP 429 "
                "Retry-After policy for Starter, Growth, or Enterprise tiers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "account_tier": {"type": "string", "enum": ["starter", "growth", "enterprise"]},
                    "current_rpm": {"type": "integer"},
                },
                "required": ["account_tier"],
            },
        },
    ]


class ToolSchemaRegistry:
    """Registry of enterprise tool schemas with semantic pruning & cache-floor integration."""

    def __init__(
        self,
        tools: Optional[list[dict[str, Any]]] = None,
        embedder: Optional[SharedEmbedder] = None,
    ) -> None:
        self.tools = tools or _build_enterprise_tools()
        self.embedder = embedder or SharedEmbedder.get_instance()
        self._tool_texts = [
            f"{t['name']}: {t['description']}" for t in self.tools
        ]
        self._tool_vecs = self.embedder.encode(self._tool_texts)

    def get_all_tools(self) -> list[dict[str, Any]]:
        return list(self.tools)

    def prune_tools(self, query: str, top_k: int = 3) -> ToolPruningResult:
        """Select the minimal relevant tool subset for a query and measure token reduction."""
        all_tokens = estimate_tokens(_canonical_tool_block(self.tools))
        if not self.tools or top_k >= len(self.tools):
            return ToolPruningResult(
                all_tools=list(self.tools),
                pruned_tools=list(self.tools),
                selected_tool_names=[t["name"] for t in self.tools],
                all_tools_tokens=all_tokens,
                pruned_tools_tokens=all_tokens,
                token_reduction_pct=0.0,
            )

        q_vec = self.embedder.encode_one(query)
        sims = np.dot(self._tool_vecs, q_vec)
        top_indices = np.argsort(-sims)[: max(1, top_k)]
        pruned = [self.tools[int(i)] for i in top_indices]
        pruned_tokens = estimate_tokens(_canonical_tool_block(pruned))
        reduction_pct = (
            round(((all_tokens - pruned_tokens) / all_tokens) * 100.0, 2)
            if all_tokens > 0
            else 0.0
        )

        return ToolPruningResult(
            all_tools=list(self.tools),
            pruned_tools=pruned,
            selected_tool_names=[t["name"] for t in pruned],
            all_tools_tokens=all_tokens,
            pruned_tools_tokens=pruned_tokens,
            token_reduction_pct=reduction_pct,
        )

    def plan_cache_with_pruning(
        self,
        model_name: str,
        query: str,
        system_instruction: str = "",
        static_context: str = "",
        top_k: int = 3,
    ) -> tuple[CachePrediction, ToolPruningResult]:
        """Wire real pruned/unpruned tool token counts into Stage 1's Paradox Solver."""
        pruning = self.prune_tools(query=query, top_k=top_k)
        base_static_text = "\n\n".join(
            part for part in (system_instruction.strip(), static_context.strip()) if part
        )
        prediction = solve_cache_boundary(
            model_name=model_name,
            base_static_tokens=estimate_tokens(base_static_text),
            all_tools_tokens=pruning.all_tools_tokens,
            pruned_tools_tokens=pruning.pruned_tools_tokens,
            dynamic_tokens=estimate_tokens(query),
        )
        return prediction, pruning
