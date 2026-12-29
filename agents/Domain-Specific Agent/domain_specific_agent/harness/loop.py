"""Bounded AgentHarness loop (B1-B5): Context -> Model -> Guardrails/Tools -> Observation -> Verify."""
from __future__ import annotations

from dataclasses import replace
import time
from typing import Any, Iterable

from domain_specific_agent.agent import DomainSpecificAgent, _determine_status
from domain_specific_agent.completion import completion_feedback, run_verify
from domain_specific_agent.config import Config
from domain_specific_agent.context import build_context
from domain_specific_agent.finalizer import build_final_answer
from domain_specific_agent.gemini_client import GeminiError
from domain_specific_agent.guardrails import Guardrails
from domain_specific_agent.memory import Memory
from domain_specific_agent.observability import Tracer, new_run_id
from domain_specific_agent.prompts import (
    SYNTH_SCHEMA,
    build_plan_prompt,
    build_plan_schema,
    build_synth_prompt,
    build_system_prompt,
)
from domain_specific_agent.schemas import (
    AgentResult,
    CandidateItem,
    DomainAgentRunResult,
    DomainPlan,
    DomainResult,
    FinalAnswer,
    StructuredConstraint,
    TerminationReason,
    ToolObservation,
    adapt_candidates,
)
from domain_specific_agent.tasks.domain_refine import verify_refined_artifact
from domain_specific_agent.termination import TerminationPolicy
from domain_specific_agent.tools import ToolSpec, build_domain_tools, refined_output_path
from domain_specific_agent.validation import (
    ContractError,
    validate_plan_response,
    validate_synthesis_response,
)


def run_tool(tool_map: dict[str, ToolSpec], name: str, args: dict[str, Any]) -> ToolObservation:
    """Execute a tool call; every error becomes an ok=False observation."""
    if name not in tool_map:
        return ToolObservation(ok=False, tool=name, error=f"Tool not found: '{name}'")
    try:
        result = tool_map[name].invoke(args)
        return ToolObservation(ok=True, tool=name, result=result)
    except Exception as exc:
        return ToolObservation(ok=False, tool=name, error=f"{type(exc).__name__}: {exc}")


class AgentHarness:
    """Model + Harness runtime for the Domain-Specific Agent (matching agents/item/ design)."""

    def __init__(
        self,
        engine: DomainSpecificAgent,
        config: Config | None = None,
        *,
        model: Any | None = None,
        tools: list[ToolSpec] | None = None,
        guardrails: Guardrails | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.engine = engine
        self.config = config or Config(domain=engine.domain)
        self.model = model
        self.tools = (
            list(tools)
            if tools is not None
            else build_domain_tools(self.engine, self.config.workspace)
        )
        self.tool_map = {t.name: t for t in self.tools}
        self.guardrails = guardrails or Guardrails(
            self.tool_map.keys(), self.config.approval_required
        )
        self.system_prompt = system_prompt or build_system_prompt(
            self.engine.knowledge, self.config.workspace
        )

    def run_refinement(
        self,
        ranked: Iterable[Any],
        query: Any,
        *,
        top_k: int = 5,
        raw_query: str | None = None,
        structured_constraints: Iterable[StructuredConstraint] = (),
        enforce_hard_constraints: bool = True,
        enable_domain_scoring: bool = True,
        use_llm: bool = True,
    ) -> DomainAgentRunResult:
        """Execute one bounded domain-refinement run with guardrails, tracing, and verification."""
        cfg = self.config
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= cfg.candidate_limit:
            raise ValueError(f"top_k must be between 1 and {cfg.candidate_limit}")

        query_text = (
            raw_query.strip()
            if raw_query is not None
            else (query if isinstance(query, str) else getattr(query, "keywords", "") or "").strip()
        )
        if len(query_text) > 2000:
            raise ValueError("Query too long")

        records = adapt_candidates(ranked)
        extra_sc = tuple(structured_constraints)

        run_id = new_run_id()
        trace = Tracer(cfg.runs_dir / f"{run_id}.jsonl", echo=cfg.echo_trace)
        policy = TerminationPolicy(cfg)
        memory = Memory(
            max_observation_chars=cfg.max_observation_chars,
            keep_recent_messages=cfg.keep_recent_messages,
        )
        memory.add("user", f"Refine {len(records)} candidates for query: {query_text} (top_k={top_k})")
        started = time.perf_counter()

        model_name = (
            getattr(self.model, "model", "none") if (use_llm and self.model is not None) else "rule_based"
        )
        trace.emit(
            "run_start",
            run_id=run_id,
            domain=self.engine.domain,
            model=model_name,
            query=query_text,
            candidate_count=len(records),
            top_k=top_k,
            tools=sorted(self.tool_map),
        )

        def finish(
            reason: TerminationReason,
            detail: str = "",
            answer: FinalAnswer | None = None,
            domain_result: DomainResult | None = None,
            output_path: str = "",
        ) -> DomainAgentRunResult:
            elapsed = round(time.perf_counter() - started, 3)
            trace.emit(
                "run_end",
                reason=reason.value,
                detail=detail,
                steps=policy.steps,
                tool_calls=policy.tool_calls,
                llm_calls=policy.llm_calls,
                elapsed_s=elapsed,
                output_path=output_path,
            )
            run = AgentResult(
                reason=reason,
                detail=detail,
                answer=answer,
                steps=policy.steps,
                tool_calls=policy.tool_calls,
                llm_calls=policy.llm_calls,
                elapsed_s=elapsed,
                trace_path=str(trace.path),
                run_id=run_id,
            )
            return DomainAgentRunResult(run=run, result=domain_result, output_path=output_path)

        def invoke_guarded_tool(
            step: int,
            name: str,
            args: dict[str, Any],
            *,
            trace_args: dict[str, Any] | None = None,
        ) -> tuple[ToolObservation | None, DomainAgentRunResult | None]:
            stop = policy.register_tool_call(name, trace_args if trace_args is not None else {})
            if stop is not None:
                trace.emit("loop_or_budget_stop", step=step, tool=name, reason=stop.reason.value)
                return None, finish(stop.reason, stop.detail)

            trace.emit("tool_call", step=step, tool=name, args=trace_args or {})
            decision = self.guardrails.check(name, trace_args or {})
            if not decision.allowed and decision.needs_approval:
                trace.emit("guardrail_needs_human", step=step, tool=name, reason=decision.reason)
                return None, finish(TerminationReason.NEEDS_HUMAN, decision.reason)

            t0 = time.perf_counter()
            if decision.allowed:
                obs = run_tool(self.tool_map, name, args)
            else:
                obs = ToolObservation(ok=False, tool=name, error=decision.reason)

            # Store lightweight summary in memory (avoid serializing raw objects)
            mem_obs = obs
            if obs.ok and isinstance(obs.result, dict) and "eligible" in obs.result:
                mem_obs = ToolObservation(
                    ok=True,
                    tool=name,
                    result={
                        "eligible_count": obs.result["eligible_count"],
                        "rejected_count": obs.result["rejected_count"],
                    },
                )
            memory.add_observation(name, mem_obs)

            if decision.allowed:
                trace.emit(
                    "tool_result",
                    step=step,
                    tool=name,
                    ok=obs.ok,
                    latency_s=round(time.perf_counter() - t0, 3),
                    error=obs.error,
                )
            else:
                trace.emit("guardrail_denied", step=step, tool=name, reason=decision.reason)
            return obs, None

        # Fast path: empty candidate list -> 0 LLM calls
        if not records:
            empty_result = DomainResult(
                domain=self.engine.domain,
                domain_version=self.engine.version,
                mode="shortlist",
                status="no_match",
                active_rules=(),
                items=(),
                groups=(),
                candidate_count=0,
                eligible_count=0,
                selected_count=0,
                transformation={"type": "shortlist", "item_ids": []},
                llm_calls=0,
                execution_mode="gemini_bounded" if (use_llm and self.model is not None) else "rule_based",
            )
            answer = build_final_answer(empty_result)
            trace.emit("final_answer", step=0, answer=answer.to_dict())
            return finish(
                TerminationReason.COMPLETED,
                "Empty candidate list handled with 0 LLM calls",
                answer=answer,
                domain_result=empty_result,
            )

        # B1: Build context and inspect domain knowledge tool
        stop = policy.begin_step()
        if stop is not None:
            return finish(stop.reason, stop.detail)
        ctx = build_context(memory, self.system_prompt)
        trace.emit("context_built", step=policy.steps, message_count=len(ctx))

        obs_k, early_stop = invoke_guarded_tool(policy.steps, "lookup_domain_knowledge", {})
        if early_stop is not None:
            return early_stop
        if obs_k is None or not obs_k.ok:
            return finish(
                TerminationReason.ERROR,
                (obs_k.error or "Knowledge tool failed") if obs_k else "Knowledge tool failed",
            )

        # B2: Planning (LLM Call #1 or deterministic plan)
        stop = policy.begin_step()
        if stop is not None:
            return finish(stop.reason, stop.detail)

        fallback_used = False
        warnings: list[str] = []
        execution_mode = "rule_based"
        plan: DomainPlan

        if use_llm and self.model is not None:
            execution_mode = "gemini_bounded"
            stop_llm = policy.register_llm_call()
            if stop_llm is not None:
                return finish(stop_llm.reason, stop_llm.detail)
            k = self.engine.knowledge
            plan_payload = {
                "query": query_text,
                "domain": k.domain,
                "domain_display_name": k.config.display_name,
                "supported_modes": list(k.config.supported_modes),
                "available_product_types": [
                    {"id": pt.id, "category": pt.category} for pt in k.product_types
                ],
                "available_criteria": [
                    {
                        "rule_id": r.id,
                        "label": r.label,
                        "aliases": list(r.query),
                        "is_absence_rule": r.is_absence_rule,
                    }
                    for r in k.rules
                ],
            }
            trace.emit("model_call", step=policy.steps, phase="planning", model=model_name)
            t_plan = time.perf_counter()
            try:
                raw_plan = self.model.generate_json(
                    build_plan_prompt(k),
                    plan_payload,
                    build_plan_schema(k.config.supported_modes),
                )
                plan = validate_plan_response(raw=raw_plan, query_text=query_text, knowledge=k)
                trace.emit(
                    "model_response",
                    step=policy.steps,
                    phase="planning",
                    latency_s=round(time.perf_counter() - t_plan, 3),
                    mode=plan.mode,
                    active_rules=list(plan.active_rule_ids),
                )
            except (GeminiError, ContractError) as exc:
                trace.emit("error", step=policy.steps, where="planning", error=str(exc))
                if cfg.fallback_policy == "strict":
                    return finish(TerminationReason.ERROR, str(exc))
                fallback_used = True
                execution_mode = "rule_based_fallback"
                warnings.append(f"fallback_triggered: {exc}")
                plan = self.engine.constraint_engine.build_deterministic_plan(
                    query_text, structured_constraints=extra_sc
                )
        else:
            plan = self.engine.constraint_engine.build_deterministic_plan(
                query_text, structured_constraints=extra_sc
            )

        if extra_sc and not plan.structured_constraints:
            plan = replace(plan, structured_constraints=extra_sc)
        memory.add("assistant", f"Plan mode={plan.mode}, rules={list(plan.active_rule_ids)}")

        # B3/B4: Deterministic Evidence + Constraints + Scoring tool
        stop = policy.begin_step()
        if stop is not None:
            return finish(stop.reason, stop.detail)

        obs_eval, early_stop = invoke_guarded_tool(
            policy.steps,
            "evaluate_and_score_candidates",
            {
                "records": records,
                "plan": plan,
                "enforce_hard_constraints": enforce_hard_constraints,
                "enable_domain_scoring": enable_domain_scoring,
            },
            trace_args={
                "candidate_count": len(records),
                "mode": plan.mode,
                "active_rules": list(plan.active_rule_ids),
            },
        )
        if early_stop is not None:
            return early_stop
        if obs_eval is None or not obs_eval.ok:
            return finish(
                TerminationReason.ERROR,
                (obs_eval.error or "Evaluation tool failed") if obs_eval else "Evaluation tool failed",
            )

        eligible_ranked = obs_eval.result["eligible"]
        rejections = obs_eval.result["rejections"]
        items_by_id: dict[str, CandidateItem] = {r.item_id: r for r in records}

        hard_c = tuple(c.to_dict() for c in plan.criteria if c.priority == "required") + tuple(
            sc.to_dict() for sc in plan.structured_constraints if sc.priority == "required"
        )
        soft_p = tuple(c.to_dict() for c in plan.criteria if c.priority == "preferred")
        excl = tuple(
            c.to_dict()
            for c in plan.criteria
            if c.priority == "exclude" or c.polarity == "negative"
        ) + tuple(
            sc.to_dict() for sc in plan.structured_constraints if sc.priority == "exclude"
        )

        # B2 (second call) or deterministic transformation
        stop = policy.begin_step()
        if stop is not None:
            return finish(stop.reason, stop.detail)

        domain_result: DomainResult
        if not eligible_ranked:
            domain_result = DomainResult(
                domain=self.engine.domain,
                domain_version=self.engine.version,
                mode=plan.mode,
                status="no_match",
                requested_product_types=plan.requested_product_types,
                active_rules=plan.active_rule_ids,
                hard_constraints=hard_c,
                soft_preferences=soft_p,
                exclusions=excl,
                unsupported_criteria=plan.unsupported_criteria,
                candidate_count=len(records),
                eligible_count=0,
                selected_count=0,
                items=(),
                groups=(),
                transformation={"type": plan.mode},
                rejection_summary=tuple(rejections),
                llm_calls=policy.llm_calls,
                execution_mode=execution_mode,
                fallback_used=fallback_used,
                warnings=tuple(warnings),
            )
        elif use_llm and self.model is not None and not fallback_used:
            stop_llm = policy.register_llm_call()
            if stop_llm is not None:
                return finish(stop_llm.reason, stop_llm.detail)
            pool = eligible_ranked[: cfg.candidate_limit]
            target = min(top_k, len(pool))
            synth_records = [
                {
                    "id": x.item_id,
                    "title": items_by_id[x.item_id].title[:250],
                    "category": items_by_id[x.item_id].category,
                    "product_type": x.detected_product_type,
                    "base_score": round(x.base_score, 5),
                    "domain_score": round(x.adjusted_score, 5),
                    "evidence": [
                        {
                            "rule_id": e.rule_id,
                            "status": e.status,
                            "field": e.field,
                            "phrase": e.phrase,
                        }
                        for e in x.evidence
                    ],
                }
                for x in pool
            ]
            trace.emit("model_call", step=policy.steps, phase="synthesis", model=model_name, target_count=target)
            t_synth = time.perf_counter()
            try:
                raw_synth = self.model.generate_json(
                    build_synth_prompt(self.engine.knowledge),
                    {
                        "query": query_text,
                        "domain": self.engine.domain,
                        "mode": plan.mode,
                        "criteria": list(plan.active_rule_ids),
                        "target_count": target,
                        "candidates": synth_records,
                    },
                    SYNTH_SCHEMA,
                )
                chosen, groups = validate_synthesis_response(
                    raw=raw_synth,
                    eligible_pool=pool,
                    items_by_id=items_by_id,
                    target_count=target,
                    mode=plan.mode,
                    knowledge=self.engine.knowledge,
                )
                trace.emit(
                    "model_response",
                    step=policy.steps,
                    phase="synthesis",
                    latency_s=round(time.perf_counter() - t_synth, 3),
                    selected_ids=[x.item_id for x in chosen],
                )
                comparison_out = None
                if plan.mode == "product_comparison":
                    t_out = self.engine.strategy.transform(plan, list(chosen), items_by_id, target)
                    comparison_out = t_out.comparison
                    transformation_payload = t_out.transformation
                elif plan.mode == "category_groups":
                    transformation_payload = {"type": "category_groups", "groups": list(groups)}
                else:
                    transformation_payload = {
                        "type": "shortlist",
                        "item_ids": [x.item_id for x in chosen],
                    }

                status = _determine_status(
                    plan=plan,
                    candidate_count=len(records),
                    eligible_count=len(eligible_ranked),
                    selected_count=len(chosen),
                    top_k=top_k,
                )
                domain_result = DomainResult(
                    domain=self.engine.domain,
                    domain_version=self.engine.version,
                    mode=plan.mode,
                    status=status,
                    requested_product_types=plan.requested_product_types,
                    active_rules=plan.active_rule_ids,
                    hard_constraints=hard_c,
                    soft_preferences=soft_p,
                    exclusions=excl,
                    unsupported_criteria=plan.unsupported_criteria,
                    candidate_count=len(records),
                    eligible_count=len(eligible_ranked),
                    selected_count=len(chosen),
                    items=chosen,
                    groups=groups,
                    transformation=transformation_payload,
                    comparison=comparison_out,
                    rejection_summary=tuple(rejections),
                    llm_calls=policy.llm_calls,
                    execution_mode=execution_mode,
                    fallback_used=fallback_used,
                    warnings=tuple(warnings),
                )
                extra_warnings = self.engine.strategy.validate_result(domain_result, plan, items_by_id)
                if extra_warnings:
                    domain_result = replace(domain_result, warnings=domain_result.warnings + extra_warnings)
            except (GeminiError, ContractError) as exc:
                trace.emit("error", step=policy.steps, where="synthesis", error=str(exc))
                if cfg.fallback_policy == "strict":
                    return finish(TerminationReason.ERROR, str(exc))
                fallback_used = True
                execution_mode = "rule_based_fallback"
                warnings.append(f"fallback_triggered: {exc}")
                domain_result = self.engine.execute_plan(
                    records=records,
                    plan=plan,
                    top_k=top_k,
                    enforce_hard_constraints=enforce_hard_constraints,
                    enable_domain_scoring=enable_domain_scoring,
                    execution_mode=execution_mode,
                    llm_calls=policy.llm_calls,
                    fallback_used=True,
                    warnings=tuple(warnings),
                )
        else:
            domain_result = self.engine.execute_plan(
                records=records,
                plan=plan,
                top_k=top_k,
                enforce_hard_constraints=enforce_hard_constraints,
                enable_domain_scoring=enable_domain_scoring,
                execution_mode=execution_mode,
                llm_calls=policy.llm_calls,
                fallback_used=fallback_used,
                warnings=tuple(warnings),
            )

        # Write verified JSON artifact into workspace via guarded tool
        out_rel = refined_output_path(domain_result.domain, query_text, top_k, domain_result.mode)
        obs_write, early_stop = invoke_guarded_tool(
            policy.steps,
            "write_refined_result",
            {"result": domain_result, "query": query_text, "top_k": top_k},
            trace_args={"output_path": out_rel, "selected_count": domain_result.selected_count},
        )
        if early_stop is not None:
            return early_stop
        if obs_write is None or not obs_write.ok:
            return finish(
                TerminationReason.ERROR,
                (obs_write.error or "Write tool failed") if obs_write else "Write tool failed",
            )

        # B5: Objective code-based completion check on workspace artifact
        eligible_ids = {x.item_id for x in eligible_ranked}

        def verify() -> tuple[bool, str]:
            return verify_refined_artifact(
                workspace=cfg.workspace,
                expected=domain_result,
                query=query_text,
                top_k=top_k,
                eligible_ids=eligible_ids,
            )

        passed, detail = run_verify(verify)
        trace.emit("completion_check", step=policy.steps, passed=passed, detail=detail)
        if not passed:
            memory.add("user", completion_feedback(detail).content)
            stop_v = policy.record_verify_failure(detail)
            if stop_v is not None:
                return finish(stop_v.reason, stop_v.detail)
            return finish(TerminationReason.STUCK, detail)

        # Finalize structured answer
        answer = build_final_answer(domain_result, output_path=out_rel)
        trace.emit("final_answer", step=policy.steps, answer=answer.to_dict())
        return finish(
            TerminationReason.COMPLETED,
            detail,
            answer=answer,
            domain_result=domain_result,
            output_path=out_rel,
        )
