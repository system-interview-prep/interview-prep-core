from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Callable, Mapping
from functools import lru_cache

from src.core.trace_logging import trace_event
from src.modules.job_descriptions.schemas import CanonicalJobDescription
from src.modules.matching.application import run_tracking
from src.modules.matching.application.targeted_reparse import reparse_partial_resume
from src.modules.matching.domain.adapters import job_description_to_matching_job
from src.modules.matching.domain.requirement_gating import (
    GateDecision,
    classify_requirement_gate,
)
from src.modules.matching.domain.schemas import (
    CanonicalJob,
    CompatibilityResult,
    EvidenceCandidateTrace,
    EvidenceSpan,
    FactorResult,
    LanguageRequirement,
    MatchRequest,
    MatchResult,
    Requirement,
    RequirementResult,
    ScoreProvenance,
    SkillRequirement,
    UnresolvedRequirement,
)
from src.modules.matching.evaluation.coverage_semantic import (
    ScoredRequirement,
    ScoredSpan,
    score_by_coverage,
)
from src.modules.matching.evaluation.requirement_evaluators import (
    evaluate_unresolved_requirement,
    select_evaluator,
)
from src.modules.matching.judge.gate_judge import gate_reading_for
from src.modules.matching.judge.reading_pass import build_reading_set
from src.modules.matching.rag.embedding import (
    EmbeddingAdapter,
    build_embedding_adapter_from_env,
    embed_texts_for,
    last_embedding_outcome,
)
from src.modules.matching.retrieval.bm25 import bm25_similarity
from src.modules.matching.retrieval.bm25_provider import (
    Bm25Provider,
    get_bm25_provider,
    track_bm25_provider,
)
from src.modules.matching.retrieval.evidence_retrieval import retrieve_named_technology_context
from src.modules.matching.retrieval.semantic import cosine_similarity
from src.modules.user_cvs.schemas import CanonicalResume

ROLE_SYNONYMS = {
    "engineer": "developer",
    "programmer": "developer",
    "coder": "developer",
    "dev": "developer",
    "architect": "lead",
    "tester": "qa",
    "qc": "qa",
    "admin": "administrator",
    "specialist": "expert",
}

POLICY_WEIGHTS = {
    # Grounded requirement satisfaction is the primary fit signal. Skill and
    # semantic factors add breadth and context, but are intentionally secondary
    # because they can overlap with requirement evidence.
    "balanced-v1": {
        "requirement_coverage": 0.80,
        "skill": 0.15,
        "experience": 0.05,
        "language": 0.05,
        "semantic": 0.20,
    },
    "skill-focus-v1": {
        "requirement_coverage": 0.50,
        "skill": 0.25,
        "experience": 0.05,
        "language": 0.05,
        "semantic": 0.15,
    },
    "experience-focus-v1": {
        "requirement_coverage": 0.50,
        "skill": 0.10,
        "experience": 0.20,
        "language": 0.05,
        "semantic": 0.15,
    },
}

_REQUIREMENT_IMPORTANCE = {"must_have": 1.0, "nice_to_have": 0.35, "context": 0.15}


def _unit(value: float) -> float:
    """Trim floating-point overshoot from a quantity that is a ratio by construction.

    ``raw_score`` and ``reliability`` are weighted means of values in [0, 1]
    divided by the sum of the same weights, so both are mathematically bounded
    by 1. Summing the weights in one order for the numerator and another for
    the denominator can still land a unit above - a 500 from
    ``FactorResult``'s ``le=1`` on an input of 1.0000000000000002. Clamping
    cannot hide a real defect: a genuine overshoot would be far larger than an
    ulp, and would show up as a score of 1.0 rather than being silently passed
    through.
    """
    return min(1.0, max(0.0, value))

# ``requirement_coverage`` already aggregates every requirement.  ``skill``,
# ``experience`` and ``language`` are slices of that same set re-read through a
# category filter, so adding them to the weighted sum counts the same evidence
# twice - for a JD whose requirements are all skills, ``skill`` is numerically
# identical to ``requirement_coverage``.  They stay in the response as
# per-category diagnostics, but only these two factors carry score weight.
_SCORING_FACTORS = frozenset({"requirement_coverage", "semantic"})

# How many evaluated requirements a JD needs before requirement coverage is
# treated as a full-confidence view of the role.  Real postings parse down to a
# single requirement surprisingly often; one requirement is a real signal but a
# thin basis for a 60%-weight factor, so confidence grows with breadth and
# saturates here rather than starting at 1.0.
_COVERAGE_BREADTH_TARGET = 5.0

# The most a requirement can earn while its CV passage is retrieved and cited
# but unconfirmed.  Deliberately below the midpoint: it must stay clearly
# weaker than a confirmed ``met`` while remaining distinguishable from an
# outright ``not_met``.  It is a ceiling, not a payment - see
# ``_unconfirmed_credit``.
_UNCONFIRMED_EVIDENCE_CREDIT = 0.45

# Quartiles of the semantic factor measured across the 1000-pair CV/JD corpus:
# p25 0.198, p50 0.279, p75 0.352, observed range 0.047-0.583.  Cosine
# similarity has no absolute meaning, so the published band states where a pair
# sits within that measured spread rather than asserting a quality threshold -
# hence "typical" rather than "good".
#
# The cuts are the quartiles themselves so each band holds the share its name
# claims, and they sit in the thin shoulders of the distribution rather than at
# the median, where the density peak would flip a pair's label on a reworded CV
# line.  Tukey's upper fence (p75 + 1.5*IQR) lands at 0.583, exactly the
# observed maximum, so there is no outlier population above p75 for a fourth
# band to describe.  Revisit these if the corpus changes materially.
_PROFILE_MATCH_P25 = 0.198
_PROFILE_MATCH_P75 = 0.352

PROFICIENCY_RANK = {
    "basic": 1,
    "beginner": 1,
    "competent": 2,
    "intermediate": 2,
    "advanced": 3,
    "expert": 3,
}

# Confidence in the document evidence assessment, not in the candidate's
# underlying ability.
_NOT_EVIDENCED_CONFIDENCE = 0.6

# Confidence attached to "found nothing" on a CV that did not parse completely.
# Low on purpose: the finding describes our reading of the document, not the
# candidate.
_INCONCLUSIVE_ABSENCE_CONFIDENCE = 0.2

# A ``not_met`` carrying one of these codes means "this CV could not be read
# well enough to conclude absence".  Such a finding is reported and scored, but
# it may not by itself disqualify a candidate; it routes the pair to review.
_INCONCLUSIVE_ABSENCE_REASON_CODES = frozenset({"skill_evidence_missing"})
# A "met" the candidate asserted about themselves and nobody has checked.
# It counts where a met counts - the requirement is no longer an open question
# and the coverage factors read it as answered - but it is not a reading of the
# CV, so it may not be the thing that carries a must-have past the gate. A
# must-have resting on one goes to a human instead of clearing itself.
_SELF_REPORT_MET_REASON_CODES = frozenset({"candidate_self_report_meets_requirement"})


def _fold(value: str | None) -> str:
    """Case-fold one item before it takes part in an order.

    The groups below are sorted so the text handed to the embedding does not
    depend on the order they arrived in - an embedding is not order-invariant.
    But sorting ran on the strings as written and the folding came afterwards,
    on the joined text, so case still decided the order: in ASCII the capitals
    sort before the lower case, and ["Python", "docker"] orders one way while
    ["PYTHON", "DOCKER"] orders the other. The same CV in capitals therefore
    produced a different text, a different vector and a different score - MR6,
    30 of 30 pairs, through every fix aimed at the cache. Fold first, then
    sort, and the order stops depending on how the CV was typed.
    """
    return (value or "").casefold()


def _requirement_label(requirement: Requirement) -> str:
    """The posting's own wording for a requirement, for scoring it on its own."""
    if isinstance(requirement, SkillRequirement):
        return requirement.raw_label or requirement.skill.label or ""
    if isinstance(requirement, UnresolvedRequirement):
        return requirement.raw_label or ""
    if isinstance(requirement, LanguageRequirement):
        level = f" {requirement.minimum_level}" if requirement.minimum_level else ""
        return f"language {requirement.language_code}{level}"
    return ""


def _requirement_gate(requirement: Requirement) -> GateDecision:
    """Ask the same question the adapter asked, of the converted requirement.

    The adapter classifies the posting's own line and spends the answer on the
    requirement's priority, which is all it needs; the class itself is not
    carried on the requirement. Rather than widen the contract to carry it,
    this asks ``classify_requirement_gate`` again, with the same function and
    the same wording the adapter used.
    """
    if isinstance(requirement, SkillRequirement):
        label = requirement.raw_label or requirement.skill.label or ""
        return classify_requirement_gate(label, "skill", gate_reading_for(label, "skill"))
    if isinstance(requirement, LanguageRequirement):
        return classify_requirement_gate(f"language {requirement.language_code}", "language")
    if isinstance(requirement, UnresolvedRequirement):
        return classify_requirement_gate(
            requirement.raw_label,
            requirement.kind,
            gate_reading_for(requirement.raw_label, requirement.kind),
        )
    return GateDecision("objective")


def _not_evidenced_text(label: str) -> str:
    return f"CV hiện tại không có bằng chứng cho {label}; tiêu chí chưa được đáp ứng theo hồ sơ đã cung cấp."


def _resume_absence_is_conclusive(resume: CanonicalResume) -> bool:
    """Whether "no skill passage found" may be read as "candidate lacks it".

    Absence is only informative when the CV was read completely.  A resume
    whose text or evidence index is partial, or whose skills section produced
    nothing at all, cannot distinguish "the candidate does not have this" from
    "we failed to read this CV" - and resolving that ambiguity against the
    candidate rejects people for a parser shortfall.
    """
    parsing = resume.parsing
    if parsing is None:
        # No parser was involved: the caller supplied structured skills
        # directly, so what is absent is absent by assertion, not by oversight.
        return True
    if resume.skills:
        # The skills section produced claims, so this CV demonstrably parsed
        # well enough for a missing skill to say something about the candidate.
        return True
    # No canonical skill at all.  That is the signature of a skills section we
    # failed to read, unless the parser explicitly reports having read it -
    # ``complete_empty`` means "read, and genuinely empty", which is a finding
    # about the CV rather than about our reading of it.
    #
    # Deliberately keyed on the section signal alone: ``raw_text_coverage`` and
    # ``evidence_index_coverage`` are reported as "partial" for every CV this
    # parser emits, so requiring "complete" there would suppress the gate for
    # every candidate rather than only the unreadable ones.
    section_coverage = parsing.canonical_section_coverage or {}
    return section_coverage.get("skills") in ("complete", "complete_empty")



def _unconfirmed_credit(result: RequirementResult) -> float:
    """What a cited-but-unconfirmed passage earns, scaled by how well it fits.

    The ceiling used to be paid out flat, to any ``unknown`` that cited any
    passage, without ever looking at the passage.  Retrieval returns its best
    k candidates whether or not any of them is about the requirement, so
    "a passage was found" is close to contentless on its own - and the credit
    was the same for a passage squarely on the subject and one that merely
    came back first.

    Two things followed.  A constant was published as a measurement: on
    jobscan_0260 of the frozen corpus every requirement was ``unknown`` with a
    citation, so the pair's requirement coverage was 45.0 exactly - the
    constant itself, carrying nothing about that candidate.  And because
    coverage is a weighted mean, a requirement paid a constant pulls the mean
    toward that constant: measured under MR2, adding a requirement nobody
    could meet raised coverage on every pair sitting below 0.45 and lowered it
    on every pair above, which is drift toward the prior rather than an
    answer about the candidate.

    Retrieval already scores how well each candidate passage fits the
    requirement, so that score decides the payout and the ceiling stays a
    ceiling.

    Where no retrieval scored the cited passage - the targeted LLM search and
    self-reported answers arrive without a trace - the flat ceiling is kept,
    because there is no measurement to scale by.  That path is unchanged and
    still drifts; it is a known residue, not a fix.
    """
    cited = set(result.evidence_refs)
    measured = [
        candidate.semantic_score
        for candidate in result.retrieval_candidates
        if candidate.evidence_ref in cited
    ]
    if not measured:
        return _UNCONFIRMED_EVIDENCE_CREDIT
    return _UNCONFIRMED_EVIDENCE_CREDIT * max(measured)

class MatchingFacade:
    """The only application entry point for one CV-to-one-JD fit assessment."""

    def __init__(
        self,
        embedder: EmbeddingAdapter | None = None,
        bm25_provider: Bm25Provider | None = None,
    ) -> None:
        self._embedder = embedder
        self._bm25_provider = bm25_provider or get_bm25_provider()

    def match(
        self,
        payload: MatchRequest,
        *,
        requirement_overrides: dict[str, RequirementResult] | None = None,
        clarification_prompts: Mapping[str, str] | None = None,
    ) -> MatchResult:
        payload = payload.model_copy(
            update={"resume": reparse_partial_resume(payload.resume, payload.job)}
        )
        started = time.perf_counter()
        requirements = self._evaluate_requirements(
            payload.resume, payload.job, clarification_prompts=clarification_prompts
        )
        requirements = self._apply_requirement_overrides(requirements, requirement_overrides)
        self._trace_requirements(payload, requirements, requirement_overrides, started)
        eligibility = self._eligibility(payload, requirements)
        compatibility_results = self._evaluate_compatibility(payload)
        compatibility_status = self._compatibility_status(compatibility_results)
        factors, warnings = self._score_factors(payload, requirements)
        self._apply_effective_weights(factors)
        diagnostic_score = self._suitability(factors)
        score_provenance = self._score_provenance(requirements, factors)
        semantic_only = score_provenance.mode == "semantic_only_estimated"
        if semantic_only:
            warnings.extend(["semantic_only_estimate", "semantic_only_score_suppressed"])
        suitability = diagnostic_score if eligibility == "eligible" and not semantic_only else None
        decision, fit_band = self._decision(eligibility, suitability, factors)
        # Derived after every strict decision above is final, from the factor
        # list those decisions already produced, so it cannot influence them.
        profile_match, profile_match_band = self._profile_match(factors)
        result = MatchResult(
            resumeId=payload.resume.resume_id,
            jobId=payload.job.job_id,
            jobVersionId=payload.job.job_version_id,
            policyVersion=payload.matching_policy.policy_version,
            eligibility=eligibility,
            compatibilityStatus=compatibility_status,
            diagnosticScore=diagnostic_score,
            suitabilityScore=suitability,
            profileMatchScore=profile_match,
            profileMatchBand=profile_match_band,
            fitBand=fit_band,
            decision=decision,
            failedMustHaveRequirements=self._failed_must_have_requirements(payload, requirements),
            requirementResults=requirements,
            compatibilityResults=compatibility_results,
            factorResults=factors,
            scoreProvenance=score_provenance,
            warnings=warnings,
            evidence=self._cited_evidence(payload.resume, requirements, factors),
        )
        run_tracking.emit_match_scored(result)
        return result

    async def match_async(
        self,
        payload: MatchRequest,
        *,
        requirement_overrides: dict[str, RequirementResult] | None = None,
    ) -> MatchResult:
        """Assess a match while keeping database I/O on the caller's event loop."""
        payload = payload.model_copy(
            update={"resume": reparse_partial_resume(payload.resume, payload.job)}
        )
        started = time.perf_counter()
        requirements = self._evaluate_requirements(payload.resume, payload.job)
        requirements = self._apply_requirement_overrides(requirements, requirement_overrides)
        self._trace_requirements(payload, requirements, requirement_overrides, started)
        eligibility = self._eligibility(payload, requirements)
        compatibility_results = self._evaluate_compatibility(payload)
        compatibility_status = self._compatibility_status(compatibility_results)
        factors, warnings = await self._score_factors_async(payload, requirements)
        self._apply_effective_weights(factors)
        diagnostic_score = self._suitability(factors)
        score_provenance = self._score_provenance(requirements, factors)
        semantic_only = score_provenance.mode == "semantic_only_estimated"
        if semantic_only:
            warnings.extend(["semantic_only_estimate", "semantic_only_score_suppressed"])
        suitability = diagnostic_score if eligibility == "eligible" and not semantic_only else None
        decision, fit_band = self._decision(eligibility, suitability, factors)
        # Derived after every strict decision above is final, from the factor
        # list those decisions already produced, so it cannot influence them.
        profile_match, profile_match_band = self._profile_match(factors)
        result = MatchResult(
            resumeId=payload.resume.resume_id,
            jobId=payload.job.job_id,
            jobVersionId=payload.job.job_version_id,
            policyVersion=payload.matching_policy.policy_version,
            eligibility=eligibility,
            compatibilityStatus=compatibility_status,
            diagnosticScore=diagnostic_score,
            suitabilityScore=suitability,
            profileMatchScore=profile_match,
            profileMatchBand=profile_match_band,
            fitBand=fit_band,
            decision=decision,
            failedMustHaveRequirements=self._failed_must_have_requirements(payload, requirements),
            requirementResults=requirements,
            compatibilityResults=compatibility_results,
            factorResults=factors,
            scoreProvenance=score_provenance,
            warnings=warnings,
            evidence=self._cited_evidence(payload.resume, requirements, factors),
        )
        run_tracking.emit_match_scored(result)
        return result

    @staticmethod
    def _trace_requirements(
        payload: MatchRequest,
        requirements: list[RequirementResult],
        overrides: dict[str, RequirementResult] | None,
        started: float,
    ) -> None:
        """One ``requirements_evaluated`` event per pass (not one row per requirement)."""
        if run_tracking.active_run() is None:
            return
        try:
            result_ids = {item.requirement_id for item in requirements}
            fields = run_tracking.requirements_fields(
                list(payload.job.requirements),
                requirements,
                {key for key in (overrides or {}) if key in result_ids},
            )
            run_tracking.emit(
                "requirements_evaluated", duration_ms=run_tracking.elapsed_ms(started), **fields
            )
        except Exception:  # noqa: BLE001 - tracking must never break matching
            pass

    @staticmethod
    def _cited_evidence(
        resume: CanonicalResume,
        requirements: list[RequirementResult],
        factors: list[FactorResult],
    ) -> list[EvidenceSpan]:
        """Return the CV spans this result cites, so clients can highlight them.

        Targeted reparse adds spans at match time that never reach the stored
        parsed CV; without this list their ids would be unresolvable.
        """
        cited: set[str] = set()
        for requirement in requirements:
            cited.update(requirement.evidence_refs)
            for concept in requirement.concept_results:
                cited.update(concept.evidence_refs)
            cited.update(candidate.evidence_ref for candidate in requirement.retrieval_candidates)
        for factor in factors:
            cited.update(factor.evidence_refs)
        return [span for span in resume.evidence if span.evidence_id in cited]

    @staticmethod
    def _evaluate_requirements(
        resume: CanonicalResume,
        job: CanonicalJob,
        *,
        clarification_prompts: Mapping[str, str] | None = None,
    ) -> list[RequirementResult]:
        document_evidence = [
            item for item in resume.evidence if item.evidence_source == "document"
        ]
        # The judge reads every unresolved requirement once, up front, so the
        # evaluators below stay synchronous and see a fixed set of readings.
        # None unless Settings.matching_judge_enabled.  The prompts exist only
        # on the clarification rescore; a first-pass match passes none.
        readings = build_reading_set(resume, job, clarification_prompts=clarification_prompts)
        results: list[RequirementResult] = []
        for requirement in job.requirements:
            # A line a CV cannot answer must not be answered. Gating already
            # keeps these out of eligibility and out of the score, but it left
            # them to the evaluators, which returned a verdict anyway: on the
            # frozen corpus "Nam từ 25 đến 35 tuổi" came back ``met``, citing
            # the candidate's degree line as the evidence for it. A posting's
            # demand about someone's sex, age or appearance may not be reported
            # as answered - nor as unanswered, which reads as the candidate
            # falling short of it. It is not a question this system asks.
            gate = _requirement_gate(requirement)
            if gate.gate_class in ("non_assessable", "soft_signal"):
                # A soft signal ("tư duy logic tốt", "năng động") used to be
                # evaluated anyway, at context weight, and came back not_met
                # for want of the posting's own words in the CV - so the
                # reader saw "chưa phù hợp" on a line no CV can answer. It
                # is reported the way the other unanswerable lines are.
                results.append(
                    RequirementResult(
                        requirementId=requirement.requirement_id,
                        status="not_applicable",
                        score=None,
                        confidence=1.0,
                        reasonCode=gate.reason_code or "requirement_not_assessable_from_a_cv",
                        evidenceExplanation=(
                            "Đây là phẩm chất hoặc thái độ làm việc, không thể đánh giá từ hồ sơ "
                            "nên không được chấm, không tham gia quyết định đủ điều kiện, và "
                            "không được tính là đáp ứng hay không đáp ứng."
                            if gate.gate_class == "soft_signal"
                            else "Yêu cầu này không thể đánh giá từ hồ sơ nên không được chấm, "
                            "không tham gia quyết định đủ điều kiện, và không được tính là "
                            "đáp ứng hay không đáp ứng."
                        ),
                    )
                )
                continue
            scoped_document_evidence = [
                item
                for item in document_evidence
                if not (item.source_block_id or "").startswith("matching-requirement:")
                or item.source_block_id == f"matching-requirement:{requirement.requirement_id}"
            ]
            answer_evidence = [
                item
                for item in resume.evidence
                if item.evidence_source == "candidate_self_report"
                and item.source_requirement_id == requirement.requirement_id
            ]
            scoped_refs = {item.evidence_id for item in answer_evidence}
            scoped_resume = resume.model_copy(
                update={"evidence": [*scoped_document_evidence, *answer_evidence]}
            )
            if isinstance(requirement, SkillRequirement):
                claims = [
                    claim
                    for claim in resume.skills
                    if claim.concept.concept_id == requirement.skill.concept_id
                    and (
                        not any(
                            ref in {
                                evidence.evidence_id
                                for evidence in resume.evidence
                                if evidence.evidence_source == "candidate_self_report"
                            }
                            for ref in claim.evidence_refs
                        )
                        or bool(scoped_refs.intersection(claim.evidence_refs))
                    )
                ]
                claim = claims[-1] if claims else None
                if claim is None:
                    recovered_evidence = [
                        item for item in scoped_document_evidence
                        if item.section in {"raw_text_llm_retrieval", "raw_text_fallback"}
                    ]
                    context_candidates = retrieve_named_technology_context(
                        requirement.skill.label,
                        requirement.raw_label or requirement.skill.label,
                        scoped_resume,
                    )
                    recovered_refs = [item.evidence_id for item in recovered_evidence]
                    context_refs = [item.evidence.evidence_id for item in context_candidates]
                    has_uncertain_evidence = bool(context_candidates or recovered_evidence)
                    # Keep uncertain, cited evidence as unknown. If neither
                    # canonical nor recovered evidence exists, the skill is
                    # not met according to the CV supplied for this match -
                    # but only when this CV can actually support that
                    # conclusion.  When its own skill section failed to parse,
                    # finding no skill evidence says the parse is incomplete,
                    # not that the candidate lacks the skill, so the finding
                    # stays ``unknown`` for review (the same rule the GPA,
                    # language and education evaluators already apply).
                    # ``unknown`` must cite a passage (schema invariant), so a
                    # CV we could not read stays ``not_met`` here and is
                    # instead held back from the eligibility gate by its
                    # reason code - see ``_INCONCLUSIVE_ABSENCE_REASON_CODES``.
                    absence_is_conclusive = _resume_absence_is_conclusive(resume)
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="unknown" if has_uncertain_evidence else "not_met",
                            score=None if has_uncertain_evidence else 0.0,
                            confidence=(
                                0.45
                                if has_uncertain_evidence
                                else _NOT_EVIDENCED_CONFIDENCE
                                if absence_is_conclusive
                                else _INCONCLUSIVE_ABSENCE_CONFIDENCE
                            ),
                            evidenceRefs=list(dict.fromkeys([*context_refs, *recovered_refs])),
                            reasonCode=(
                                "skill_semantic_context_needs_confirmation"
                                if context_candidates
                                else "skill_retrieved_evidence_needs_confirmation"
                                if recovered_evidence
                                else "skill_not_evidenced"
                                if absence_is_conclusive
                                else "skill_evidence_missing"
                            ),
                            evidenceExplanation=(
                                "CV source passage was recovered but still needs confirmation."
                                if has_uncertain_evidence
                                else _not_evidenced_text(requirement.skill.label)
                                if absence_is_conclusive
                                else (
                                    f"CV này chưa bóc tách được phần kỹ năng nên chưa thể kết luận "
                                    f"“{requirement.skill.label}” là thiếu; cần kiểm tra lại bản gốc."
                                )
                            ),
                            retrievalCandidates=[
                                EvidenceCandidateTrace(**item.trace(rank=index, evidence_strength="applied"))
                                for index, item in enumerate(context_candidates, start=1)
                            ],
                        )
                    )
                elif not claim.evidence_refs:
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="not_met",
                            score=0.0,
                            confidence=_NOT_EVIDENCED_CONFIDENCE,
                            evidenceRefs=[],
                            reasonCode="skill_not_evidenced",
                            evidenceExplanation=_not_evidenced_text(requirement.skill.label),
                        )
                    )
                elif requirement.operator == "proficiency_gte" and claim.proficiency_level is None:
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="unknown" if claim.evidence_refs else "not_met",
                            confidence=(claim.confidence or 0.5) if claim.evidence_refs else 0.9,
                            evidenceRefs=claim.evidence_refs,
                            reasonCode=(
                                "skill_level_not_evidenced"
                                if claim.evidence_refs
                                else "skill_not_found"
                            ),
                            evidenceExplanation=(
                                "CV có nhắc đến kỹ năng này nhưng chưa nêu rõ cấp độ."
                                if claim.evidence_refs
                                else f"Không tìm thấy “{requirement.skill.label}” trong CV hiện tại."
                            ),
                        )
                    )
                elif (
                    requirement.operator == "proficiency_gte"
                    and PROFICIENCY_RANK[claim.proficiency_level]  # type: ignore[index]
                    < PROFICIENCY_RANK[requirement.minimum_proficiency_level]  # type: ignore[index]
                ):
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="not_met",
                            score=0.0,
                            confidence=claim.confidence or 1.0,
                            evidenceRefs=claim.evidence_refs,
                            reasonCode="skill_level_below_minimum",
                        )
                    )
                elif requirement.operator == "gte" and claim.experience_months is None:
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="unknown" if claim.evidence_refs else "not_met",
                            confidence=(claim.confidence or 0.5) if claim.evidence_refs else 0.9,
                            evidenceRefs=claim.evidence_refs,
                            reasonCode=(
                                "skill_duration_not_evidenced"
                                if claim.evidence_refs
                                else "skill_not_found"
                            ),
                            evidenceExplanation=(
                                "CV có nhắc đến kỹ năng này nhưng chưa nêu rõ thời lượng kinh nghiệm."
                                if claim.evidence_refs
                                else f"Không tìm thấy “{requirement.skill.label}” trong CV hiện tại."
                            ),
                        )
                    )
                elif (
                    requirement.operator == "gte"
                    and claim.experience_months < requirement.minimum_experience_months  # type: ignore[operator]
                ):
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="not_met",
                            score=0.0,
                            confidence=claim.confidence or 1.0,
                            evidenceRefs=claim.evidence_refs,
                            reasonCode="skill_duration_below_minimum",
                        )
                    )
                else:
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="met" if claim.evidence_refs else "not_met",
                            score=1.0 if claim.evidence_refs else 0.0,
                            confidence=(claim.confidence or 1.0) if claim.evidence_refs else 0.9,
                            evidenceRefs=claim.evidence_refs,
                            reasonCode=(
                                "skill_and_level_evidenced"
                                if requirement.operator == "proficiency_gte"
                                else "skill_evidenced"
                            ) if claim.evidence_refs else "skill_not_found",
                            evidenceExplanation=(
                                None
                                if claim.evidence_refs
                                else f"Không tìm thấy “{requirement.skill.label}” trong CV hiện tại."
                            ),
                        )
                    )
            elif isinstance(requirement, LanguageRequirement):
                claims = [
                    language
                    for language in resume.languages
                    if language.code == requirement.language_code
                    and (
                        not any(
                            ref in {
                                evidence.evidence_id
                                for evidence in resume.evidence
                                if evidence.evidence_source == "candidate_self_report"
                            }
                            for ref in language.evidence_refs
                        )
                        or bool(scoped_refs.intersection(language.evidence_refs))
                    )
                ]
                claim = claims[-1] if claims else None
                if claim is None or not claim.evidence_refs:
                    recovered_evidence = [
                        item for item in scoped_document_evidence
                        if item.section in {"raw_text_llm_retrieval", "raw_text_fallback"}
                    ]
                    unresolved = bool(recovered_evidence)
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="unknown" if unresolved else "not_met",
                            score=None if unresolved else 0.0,
                            confidence=0.45 if recovered_evidence else (0.0 if unresolved else 0.9),
                            evidenceRefs=[item.evidence_id for item in recovered_evidence],
                            reasonCode=(
                                "language_retrieved_evidence_needs_confirmation"
                                if recovered_evidence
                                else "language_not_found"
                            ),
                            evidenceExplanation=(
                                "CV source passage was recovered, but language proficiency still needs confirmation."
                                if recovered_evidence
                                else f"Language {requirement.language_code} was not found in the CV."
                            ),
                        )
                    )
                elif requirement.operator == "equal" and claim.level is None:
                    has_cited_mention = bool(claim and claim.evidence_refs)
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="unknown" if has_cited_mention else "not_met",
                            confidence=0.45 if has_cited_mention else 0.9,
                            evidenceRefs=[] if claim is None else claim.evidence_refs,
                            reasonCode=(
                                "language_level_not_evidenced"
                                if has_cited_mention
                                else "language_not_found"
                            ),
                            evidenceExplanation=(
                                "CV có nhắc đến ngoại ngữ này nhưng chưa nêu rõ trình độ."
                                if has_cited_mention
                                else f"Không tìm thấy “{requirement.language_code}” trong CV hiện tại."
                            ),
                        )
                    )
                elif requirement.operator == "equal" and claim.level != requirement.minimum_level:
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="not_met",
                            score=0.0,
                            confidence=1.0,
                            evidenceRefs=claim.evidence_refs,
                            reasonCode="language_level_not_equal",
                        )
                    )
                else:
                    results.append(
                        RequirementResult(
                            requirementId=requirement.requirement_id,
                            status="met" if claim.evidence_refs else "not_met",
                            score=1.0 if claim.evidence_refs else 0.0,
                            confidence=1.0 if claim.evidence_refs else 0.9,
                            evidenceRefs=claim.evidence_refs,
                            reasonCode="language_evidenced" if claim.evidence_refs else "language_not_found",
                            evidenceExplanation=(
                                None
                                if claim.evidence_refs
                                else f"Không tìm thấy “{requirement.language_code}” trong CV hiện tại."
                            ),
                        )
                    )
            elif isinstance(requirement, UnresolvedRequirement):
                results.append(
                    evaluate_unresolved_requirement(requirement, scoped_resume, readings)
                )
        # Structured skill/language requirements historically bypassed the
        # evaluator trace. Emit the same grounded event shape so every
        # requirement can be audited, including preferred Docker/Linux rows.
        for requirement, result in zip(job.requirements, results, strict=True):
            if not isinstance(requirement, (SkillRequirement, LanguageRequirement)):
                continue
            trace_event(
                "matching",
                "requirement_evaluated",
                requirement_id=requirement.requirement_id,
                requirement_kind="skill" if isinstance(requirement, SkillRequirement) else "language",
                evaluator="knowledge_skill" if isinstance(requirement, SkillRequirement) else "language",
                evaluator_category="skill" if isinstance(requirement, SkillRequirement) else "language",
                result_status=result.status,
                reason_code=result.reason_code,
                score=result.score,
                confidence=result.confidence,
                evidence_refs=result.evidence_refs,
                resolution_source="canonical_evidence",
                matched_aliases=[],
                concept_results=[],
                retrieval_candidates=[
                    candidate.model_dump(by_alias=True) for candidate in result.retrieval_candidates
                ],
                decision_basis={
                    "raw_coverage": resume.parsing.raw_text_coverage if resume.parsing else "legacy",
                    "section_coverage": resume.parsing.canonical_section_coverage if resume.parsing else {},
                    "evidence_coverage": (
                        resume.parsing.evidence_index_coverage if resume.parsing else "legacy"
                    ),
                    "threshold_version": "semantic-expansion-v1",
                    "required_strength": "applied" if isinstance(requirement, SkillRequirement) else None,
                    "operator": "atomic",
                },
                required_months=(
                    requirement.minimum_experience_months
                    if isinstance(requirement, SkillRequirement)
                    else None
                ),
                total_verified_months=None,
                counted_employment_refs=[],
                merged_interval_count=None,
                evidence_coverage=resume.parsing.evidence_index_coverage if resume.parsing else "legacy",
                raw_text_coverage=resume.parsing.raw_text_coverage if resume.parsing else "legacy",
                canonical_section_coverage=(
                    resume.parsing.canonical_section_coverage if resume.parsing else {}
                ),
                retrieval_methods=["structured_concept_refs", "exact_alias_phrase", "generic_token_overlap"]
                + (
                    [candidate.retrieval_method for candidate in result.retrieval_candidates]
                    if result.retrieval_candidates
                    else []
                ),
            )
        return results

    @staticmethod
    def _apply_requirement_overrides(
        results: list[RequirementResult],
        overrides: dict[str, RequirementResult] | None,
    ) -> list[RequirementResult]:
        if not overrides:
            return results
        return [overrides.get(result.requirement_id, result) for result in results]

    @staticmethod
    def _eligibility(payload: MatchRequest, results: list[RequirementResult]) -> str:
        must = [
            result
            for requirement, result in zip(payload.job.requirements, results, strict=True)
            if requirement.priority == "must_have"
        ]
        # A must-have may only disqualify when the CV could actually support
        # that conclusion.  "We found nothing in a CV we could not fully read"
        # is a gap in our reading, and rejecting on it turns a parser shortfall
        # into a rejection the candidate cannot see or answer.
        disqualifying = [
            result
            for result in must
            if result.status == "not_met"
            and result.reason_code not in _INCONCLUSIVE_ABSENCE_REASON_CODES
        ]
        inconclusive = [
            result
            for result in must
            if result.status == "not_met"
            and result.reason_code in _INCONCLUSIVE_ABSENCE_REASON_CODES
        ]
        # Provenance decides, not the reason code alone.  The judge files a
        # ``met`` it reached from the candidate's own answer under its usual
        # code, ``requirement_judged_satisfied``, and that code is not in the
        # set - so a must-have resting on an unverified reply went straight
        # through the gate it was meant to stop at.  The sources map already
        # names the answer; the gate reads it.
        self_reported = [
            result
            for result in must
            if result.status == "met"
            and (
                result.reason_code in _SELF_REPORT_MET_REASON_CODES
                or "candidate_self_report" in result.evidence_sources.values()
            )
        ]
        if payload.matching_policy.must_have_mode == "strict" and disqualifying:
            return "ineligible"
        if payload.matching_policy.unknown_handling == "manual_review" and (
            any(result.status == "unknown" for result in must) or inconclusive or self_reported
        ):
            return "review_required"
        return "eligible"

    @staticmethod
    def _failed_must_have_requirements(
        payload: MatchRequest, results: list[RequirementResult]
    ) -> list[str]:
        # Mirrors ``_eligibility``: only requirements that actually disqualify
        # are reported as failed.  An absence we could not confirm is surfaced
        # through its reason code and the review decision, not as a failure
        # charged to the candidate.
        return [
            requirement.requirement_id
            for requirement, result in zip(payload.job.requirements, results, strict=True)
            if requirement.priority == "must_have"
            and result.status == "not_met"
            and result.reason_code not in _INCONCLUSIVE_ABSENCE_REASON_CODES
        ]

    def _score_factors(
        self, payload: MatchRequest, requirements: list[RequirementResult]
    ) -> tuple[list[FactorResult], list[str]]:
        weights = POLICY_WEIGHTS[payload.matching_policy.policy_version]
        pairs = list(zip(payload.job.requirements, requirements, strict=True))
        factors = [
            self._requirement_coverage_factor(weights["requirement_coverage"], pairs),
            self._requirement_factor(
                "skill",
                weights["skill"],
                pairs,
                lambda requirement: self._requirement_category(requirement) == "skill",
            ),
            self._experience_factor(payload, weights["experience"], pairs),
            self._requirement_factor(
                "language",
                weights["language"],
                pairs,
                lambda requirement: self._requirement_category(requirement) == "language",
            ),
        ]
        semantic, warning = self._semantic_factor(payload, weights["semantic"])
        factors.append(semantic)
        return factors, [warning] if warning else []

    async def _score_factors_async(
        self, payload: MatchRequest, requirements: list[RequirementResult]
    ) -> tuple[list[FactorResult], list[str]]:
        weights = POLICY_WEIGHTS[payload.matching_policy.policy_version]
        pairs = list(zip(payload.job.requirements, requirements, strict=True))
        factors = [
            self._requirement_coverage_factor(weights["requirement_coverage"], pairs),
            self._requirement_factor(
                "skill", weights["skill"], pairs, lambda r: self._requirement_category(r) == "skill"
            ),
            self._experience_factor(payload, weights["experience"], pairs),
            self._requirement_factor(
                "language", weights["language"], pairs, lambda r: self._requirement_category(r) == "language"
            ),
        ]
        semantic, warning = await self._semantic_factor_async(payload, weights["semantic"])
        factors.append(semantic)
        return factors, [warning] if warning else []

    @staticmethod
    def _requirement_coverage_factor(
        policy_weight: float,
        pairs: list[tuple[Requirement, RequirementResult]],
    ) -> FactorResult:
        applicable = [
            (requirement, result)
            for requirement, result in pairs
            if result.status != "not_applicable" and result.reason_code != "requirement_evaluator_unsupported"
        ]
        if not applicable:
            return FactorResult(
                factor="requirement_coverage",
                status="not_applicable",
                reliability=0.0,
                policyWeight=policy_weight,
                effectiveWeight=0.0,
            )
        # An ``unknown`` that cites retrieved CV evidence is not the same as an
        # ``unknown`` with nothing behind it: the passage was found, only its
        # confirmation is pending.  Dropping both alike discards the weaker of
        # the two real signals, so cited-but-unconfirmed evidence earns partial
        # credit here while its ``unknown`` status - and therefore the review
        # decision it triggers - stays untouched.  How much it earns is set by
        # how well the passage fits, not by the fact that one came back:
        # see ``_unconfirmed_credit``.
        evaluated = [
            (requirement, result, result.score)
            for requirement, result in applicable
            if result.score is not None
        ] + [
            (requirement, result, _unconfirmed_credit(result))
            for requirement, result in applicable
            if result.score is None and result.status == "unknown" and result.evidence_refs
        ]
        evidence = list(dict.fromkeys(ref for _, result in applicable for ref in result.evidence_refs))
        applicable_weight = sum(
            _REQUIREMENT_IMPORTANCE[requirement.priority] for requirement, _ in applicable
        )
        evaluated_weight = sum(
            _REQUIREMENT_IMPORTANCE[requirement.priority] for requirement, _, _ in evaluated
        )
        if not evaluated:
            return FactorResult(
                factor="requirement_coverage",
                status="unknown",
                reliability=0.0,
                policyWeight=policy_weight,
                effectiveWeight=0.0,
                evidenceRefs=evidence,
                warningCode="requirements_not_evaluated",
            )
        score = (
            sum(
                _REQUIREMENT_IMPORTANCE[requirement.priority] * (credit or 0.0)
                for requirement, _, credit in evaluated
            )
            / evaluated_weight
        )
        # Unknown evidence is excluded from satisfaction, but lowers confidence
        # through reliability rather than being silently counted as a failure.
        evaluated_share = evaluated_weight / applicable_weight
        # A JD parsed down to one requirement says little about overall fit.
        # Confidence in requirement coverage therefore grows with how many
        # requirements were actually assessed and saturates at the target, so a
        # thin extraction leans on semantic context instead of turning one
        # requirement into the whole verdict.
        breadth = min(1.0, (len(evaluated) / _COVERAGE_BREADTH_TARGET) ** 0.5)
        return FactorResult(
            factor="requirement_coverage",
            status="scored",
            rawScore=_unit(score),
            reliability=_unit(evaluated_share * breadth),
            policyWeight=policy_weight,
            effectiveWeight=0.0,
            evidenceRefs=evidence,
        )

    def _experience_factor(
        self,
        payload: MatchRequest,
        policy_weight: float,
        pairs: list[tuple[Requirement, RequirementResult]],
    ) -> FactorResult:
        del payload
        return self._requirement_factor(
            "experience",
            policy_weight,
            pairs,
            lambda requirement: self._requirement_category(requirement) == "experience",
        )

    @staticmethod
    def _requirement_category(requirement: Requirement) -> str | None:
        if isinstance(requirement, SkillRequirement):
            return "skill"
        if isinstance(requirement, LanguageRequirement):
            return "language"
        if isinstance(requirement, UnresolvedRequirement):
            selection = select_evaluator(requirement)
            return selection.category if selection else None
        return None

    @staticmethod
    def _requirement_factor(
        factor: str,
        policy_weight: float,
        pairs: list[tuple[Requirement, RequirementResult]],
        predicate: Callable[[Requirement], bool],
    ) -> FactorResult:
        selected = [(requirement, result) for requirement, result in pairs if predicate(requirement)]
        if not selected:
            return FactorResult(
                factor=factor,
                status="not_applicable",
                reliability=0.0,
                policyWeight=policy_weight,
                effectiveWeight=0.0,
            )
        scored = [result for _, result in selected if result.score is not None]
        evidence = list(dict.fromkeys(ref for _, result in selected for ref in result.evidence_refs))
        if not scored:
            return FactorResult(
                factor=factor,
                status="unknown",
                reliability=0.0,
                policyWeight=policy_weight,
                effectiveWeight=0.0,
                evidenceRefs=evidence,
                warningCode="factor_not_evidenced",
            )
        score = _unit(sum(result.score for result in scored if result.score is not None) / len(scored))
        reliability = _unit(sum(result.confidence for result in scored) / len(scored))
        return FactorResult(
            factor=factor,
            status="scored",
            rawScore=score,
            reliability=reliability,
            policyWeight=policy_weight,
            effectiveWeight=0.0,
            evidenceRefs=evidence,
        )

    def _semantic_factor(
        self,
        payload: MatchRequest,
        policy_weight: float,
        sparse_score: float | None = None,
        *,
        started: float | None = None,
        bm25_used: str | None = None,
        sparse_resolved: bool = False,
    ) -> tuple[FactorResult, str | None]:
        started = time.perf_counter() if started is None else started
        with track_bm25_provider() as used:
            factor, warning, outcome = self._semantic_factor_scored(
                payload, policy_weight, sparse_score, sparse_resolved=sparse_resolved
            )
        if run_tracking.active_run() is not None:
            policy = payload.matching_policy
            run_tracking.emit(
                "semantic_scored",
                mode=policy.semantic_mode,
                bm25_provider_used=(
                    "in_memory"
                    if policy.bm25_provider_mode == "in_memory"
                    else bm25_used or used.get("provider")
                ),
                sparse_score=factor.sparse_score,
                dense_score=factor.dense_score,
                embedding_outcome=outcome,
                warning_code=warning,
                duration_ms=run_tracking.elapsed_ms(started),
            )
        return factor, warning

    def _semantic_factor_scored(
        self,
        payload: MatchRequest,
        policy_weight: float,
        sparse_score: float | None = None,
        *,
        sparse_resolved: bool = False,
    ) -> tuple[FactorResult, str | None, str | None]:
        """The semantic factor, its warning, and the embedding outcome
        (ok | disk_cache | disabled | error, None when no embedding was needed)."""
        if payload.matching_policy.semantic_aggregation == "requirement_coverage":
            return self._coverage_semantic_factor(payload, policy_weight)
        contextual_resume_text = [
            value for value in (payload.resume.profile.headline, payload.resume.profile.summary) if value
        ]
        # Each group below is sorted before it joins the text. An embedding is
        # not order-invariant, so leaving the incoming array order in meant a
        # posting whose requirements were merely listed differently scored
        # differently.
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (claim.concept.label for claim in payload.resume.skills))))
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (item.label for item in payload.resume.career_classifications))))
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (project.name for project in payload.resume.projects))))
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (
            text for employment in payload.resume.employment for text in employment.responsibilities
        ))))
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (
            achievement.text
            for employment in payload.resume.employment
            for achievement in employment.achievements
        ))))
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (
            project.description for project in payload.resume.projects if project.description
        ))))
        contextual_job_text = [value for value in (payload.job.job_title,) if value]
        contextual_job_text.extend(sorted(set(_fold(x) for x in (
            item.raw_label for item in payload.job.requirements if isinstance(item, UnresolvedRequirement)
        ))))
        contextual_job_text.extend(sorted(set(_fold(x) for x in (
            item.skill.label for item in payload.job.requirements if isinstance(item, SkillRequirement)
        ))))
        contextual_job_text.extend(sorted(set(_fold(x) for x in (item.text for item in payload.job.responsibilities))))
        contextual_job_text.extend(sorted(set(_fold(x) for x in (item.label for item in payload.job.career_classifications))))
        # Folded to lower case before it reaches the embedding. Case carries no
        # meaning for a skill label, but an embedding is case sensitive: the same
        # CV written in capitals scored 2.6 to 5.0 points lower on every pair
        # tested (MR6). The sparse half is unaffected - its query already goes
        # through tokenize_text, which casefolds.
        resume_text = ("\n".join(contextual_resume_text) or "\n".join(
            item.text for item in payload.resume.evidence
        )).casefold()
        job_text = ("\n".join(contextual_job_text) or "\n".join(item.text for item in payload.job.evidence)).casefold()
        if not resume_text or not job_text:
            return (*self._unknown_semantic(policy_weight, "semantic_input_not_evidenced"), None)

        mode = payload.matching_policy.semantic_mode
        bm25_w = payload.matching_policy.bm25_weight

        if not sparse_resolved and sparse_score is None and mode != "dense_only":
            if payload.matching_policy.bm25_provider_mode == "in_memory":
                sparse_score = bm25_similarity(job_text, resume_text)
            else:
                doc_id = payload.resume.document_id or payload.resume.resume_id
                sparse_score = self._bm25_provider.score(
                    query_text=job_text, doc_text=resume_text, doc_id=doc_id
                )

        sparse_warning: str | None = None
        if sparse_score is None and mode != "dense_only":
            # The index could not answer: this CV has no stored text, or
            # ParadeDB was unreachable. Nothing is borrowed from the in-memory
            # formula - it is on a different scale, so quoting it would report a
            # score nobody computed. Embeddings need no index, so semantic is
            # still scored, on dense alone, and the caller is told which half
            # is missing.
            sparse_warning = "semantic_sparse_unavailable"
            mode = "dense_only"

        if mode == "sparse_only":
            return (
                FactorResult(
                    factor="semantic",
                    status="scored",
                    rawScore=_unit(sparse_score),
                    reliability=0.90,
                    policyWeight=policy_weight,
                    effectiveWeight=0.0,
                    evidenceRefs=[item.evidence_id for item in payload.resume.evidence],
                    sparseScore=sparse_score,
                ),
                None,
                None,
            )

        dense_score: float | None = None
        embedding_outcome = "ok"
        dense_disabled: bool = False
        try:
            # Reuse one provider client for the facade lifetime. Apart from reducing
            # connection setup overhead, this lets disk-cache hits stay local across
            # every pair in a batch evaluation.
            if self._embedder is None:
                self._embedder = build_embedding_adapter_from_env()
            embedder = self._embedder
            vectors = embed_texts_for(
                embedder, [resume_text, job_text], purpose="matching.semantic.embeddings"
            )
            if len(vectors) != 2:
                raise ValueError("embedding provider returned an invalid vector count")
            dense_score = cosine_similarity(vectors[0], vectors[1])
            embedding_outcome = last_embedding_outcome() or "ok"
        except Exception as exc:
            dense_score = None
            embedding_outcome = "error"
            if "disabled" in str(exc).lower():
                dense_disabled = True
                embedding_outcome = "disabled"

        if dense_score is not None:
            if mode == "dense_only":
                final_score = dense_score
            else:  # hybrid
                final_score = (1.0 - bm25_w) * dense_score + bm25_w * sparse_score
            # Reliability drops when half the hybrid signal is missing.
            reliability = 0.85 if sparse_warning else 1.0

            return (
                FactorResult(
                    factor="semantic",
                    status="scored",
                    rawScore=_unit(round(final_score, 4)),
                    reliability=reliability,
                    policyWeight=policy_weight,
                    effectiveWeight=0.0,
                    evidenceRefs=[item.evidence_id for item in payload.resume.evidence],
                    denseScore=round(dense_score, 4),
                    sparseScore=None if sparse_score is None else round(sparse_score, 4),
                ),
                sparse_warning,
                embedding_outcome,
            )

        # When semantic is explicitly disabled, preserve the disabled semantic contract
        if dense_disabled:
            return (*self._unknown_semantic(policy_weight, "semantic_scorer_unavailable"), embedding_outcome)

        # Dense failed unexpectedly: graceful sparse degradation
        if sparse_score is not None and sparse_score > 0.0:
            return (
                FactorResult(
                    factor="semantic",
                    status="scored",
                    rawScore=_unit(round(sparse_score, 4)),
                    reliability=0.85,
                    policyWeight=policy_weight,
                    effectiveWeight=0.0,
                    evidenceRefs=[item.evidence_id for item in payload.resume.evidence],
                    sparseScore=round(sparse_score, 4),
                ),
                "semantic_dense_provider_fallback_to_sparse",
                embedding_outcome,
            )

        return (
            *self._unknown_semantic(
                policy_weight,
                "semantic_sparse_unavailable" if sparse_warning else "semantic_scorer_unavailable",
            ),
            embedding_outcome,
        )

    def _coverage_semantic_factor(
        self, payload: MatchRequest, policy_weight: float
    ) -> tuple[FactorResult, str | None, str | None]:
        """Score the pair by the share of its needs the CV answers.

        Each requirement is scored against CV passages on the available
        lexical and dense signals, then evidence is assigned under a budget.
        """
        requirements = [
            ScoredRequirement(
                requirement_id=item.requirement_id,
                priority=item.priority,
                # The dense embedding provider is case-sensitive. Fold both
                # sides before scoring so case-only edits to a CV are inert.
                text=_requirement_label(item).casefold(),
            )
            for item in payload.job.requirements
        ]
        spans = [
            ScoredSpan(evidence_id=item.evidence_id, text=item.text.casefold())
            for item in payload.resume.evidence
            if item.text and not (item.source_block_id or "").startswith("matching-requirement:")
        ]

        mode = payload.matching_policy.semantic_mode
        vectors: dict[str, list[float]] = {}
        embedding_outcome: str | None = None
        warning: str | None = None
        if mode != "sparse_only" and requirements and spans:
            texts = sorted({item.text for item in requirements if item.text.strip()} | {
                item.text for item in spans
            })
            try:
                if self._embedder is None:
                    self._embedder = build_embedding_adapter_from_env()
                embedded = embed_texts_for(
                    self._embedder, texts, purpose="matching.semantic.embeddings"
                )
                if len(embedded) != len(texts):
                    raise ValueError("embedding provider returned an invalid vector count")
                vectors = dict(zip(texts, embedded, strict=True))
                embedding_outcome = last_embedding_outcome() or "ok"
            except Exception as exc:  # noqa: BLE001 - a missing half is reported, not raised
                vectors = {}
                embedding_outcome = "disabled" if "disabled" in str(exc).lower() else "error"
                if mode == "dense_only":
                    factor, warning = self._unknown_semantic(policy_weight, "semantic_scorer_unavailable")
                    return factor, warning, embedding_outcome
                warning = "semantic_dense_provider_fallback_to_sparse"

        def dense(left: str, right: str) -> float | None:
            if left not in vectors or right not in vectors:
                return None
            return cosine_similarity(vectors[left], vectors[right])

        def sparse(left: str, right: str) -> float | None:
            if mode == "dense_only":
                return None
            return bm25_similarity(left, right, reference_length=40.0)

        result = score_by_coverage(
            requirements,
            spans,
            sparse_similarity=sparse,
            dense_similarity=dense if vectors else None,
            bm25_weight=payload.matching_policy.bm25_weight,
        )
        if result is None:
            return (
                *self._unknown_semantic(policy_weight, "semantic_input_not_evidenced"),
                embedding_outcome,
            )
        if run_tracking.active_run() is not None:
            run_tracking.emit(
                "semantic_coverage_diagnostics",
                best_pair_similarity=result.best_pair_similarity,
                accepted_pair_count=len(result.similarity),
                answered_requirement_count=len(result.answered_requirement_ids),
            )
        return (
            FactorResult(
                factor="semantic",
                status="scored",
                rawScore=_unit(round(result.score, 4)),
                reliability=1.0 if vectors else 0.85,
                policyWeight=policy_weight,
                effectiveWeight=0.0,
                evidenceRefs=list(result.evidence_refs),
                denseScore=result.mean_dense,
                sparseScore=result.mean_sparse,
            ),
            warning,
            embedding_outcome,
        )

    async def _semantic_factor_async(
        self, payload: MatchRequest, policy_weight: float
    ) -> tuple[FactorResult, str | None]:
        """Async equivalent of the semantic factor's sparse-score portion."""
        started = time.perf_counter()
        if payload.matching_policy.semantic_aggregation == "requirement_coverage":
            # Coverage scores each requirement against each passage, so the
            # document-level index query this method exists to make would be
            # work nobody reads.
            return self._semantic_factor(payload, policy_weight, started=started)
        contextual_resume_text = [
            value for value in (payload.resume.profile.headline, payload.resume.profile.summary) if value
        ]
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (claim.concept.label for claim in payload.resume.skills))))
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (item.label for item in payload.resume.career_classifications))))
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (project.name for project in payload.resume.projects))))
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (
            text for employment in payload.resume.employment for text in employment.responsibilities
        ))))
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (
            achievement.text
            for employment in payload.resume.employment
            for achievement in employment.achievements
        ))))
        contextual_resume_text.extend(sorted(set(_fold(x) for x in (
            project.description for project in payload.resume.projects if project.description
        ))))
        contextual_job_text = [value for value in (payload.job.job_title,) if value]
        contextual_job_text.extend(sorted(set(_fold(x) for x in (
            item.raw_label for item in payload.job.requirements if isinstance(item, UnresolvedRequirement)
        ))))
        contextual_job_text.extend(sorted(set(_fold(x) for x in (
            item.skill.label for item in payload.job.requirements if isinstance(item, SkillRequirement)
        ))))
        contextual_job_text.extend(sorted(set(_fold(x) for x in (item.text for item in payload.job.responsibilities))))
        contextual_job_text.extend(sorted(set(_fold(x) for x in (item.label for item in payload.job.career_classifications))))
        # Folded to lower case before it reaches the embedding. Case carries no
        # meaning for a skill label, but an embedding is case sensitive: the same
        # CV written in capitals scored 2.6 to 5.0 points lower on every pair
        # tested (MR6). The sparse half is unaffected - its query already goes
        # through tokenize_text, which casefolds.
        resume_text = ("\n".join(contextual_resume_text) or "\n".join(
            item.text for item in payload.resume.evidence
        )).casefold()
        job_text = ("\n".join(contextual_job_text) or "\n".join(item.text for item in payload.job.evidence)).casefold()
        if not resume_text or not job_text:
            return self._semantic_factor(payload, policy_weight, started=started)
        bm25_used: str | None = None
        sparse_score: float | None = None
        if payload.matching_policy.semantic_mode == "dense_only":
            pass  # embeddings only: the index is not consulted at all
        elif payload.matching_policy.bm25_provider_mode == "in_memory":
            sparse_score = bm25_similarity(job_text, resume_text)
        else:
            with track_bm25_provider() as used:
                sparse_score = await self._bm25_provider.score_async(
                    query_text=job_text,
                    doc_text=resume_text,
                    doc_id=payload.resume.document_id or payload.resume.resume_id,
                )
            bm25_used = used.get("provider")

        # The remaining semantic work is CPU-only and shares the established
        # scoring implementation without touching the database again.
        return self._semantic_factor(
            payload,
            policy_weight,
            sparse_score=sparse_score,
            started=started,
            bm25_used=bm25_used,
            sparse_resolved=True,
        )

    @staticmethod
    def _token_overlap(left: str | None, right: str | None) -> float:
        def tokens(value: str | None) -> set[str]:
            normalized = unicodedata.normalize("NFKD", value or "")
            ascii_value = "".join(char for char in normalized if not unicodedata.combining(char))
            raw_tokens = set(re.findall(r"[a-z0-9+#.]+", ascii_value.casefold()))
            return {ROLE_SYNONYMS.get(t, t) for t in raw_tokens}

        left_tokens, right_tokens = tokens(left), tokens(right)
        if not left_tokens or not right_tokens:
            return 0.0
        return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)

    @staticmethod
    def _evaluate_compatibility(payload: MatchRequest) -> list[CompatibilityResult]:
        preferences = payload.candidate_preferences
        job = payload.job
        results: list[CompatibilityResult] = []

        if job.work_mode is None:
            results.append(
                CompatibilityResult(
                    criterion="work_mode",
                    status="not_applicable",
                    confidence=1.0,
                    reasonCode="job_work_mode_not_specified",
                )
            )
        elif not preferences.accepted_work_modes:
            results.append(
                CompatibilityResult(
                    criterion="work_mode",
                    status="unknown",
                    confidence=0.0,
                    reasonCode="candidate_work_mode_preference_missing",
                )
            )
        else:
            compatible = job.work_mode in preferences.accepted_work_modes
            results.append(
                CompatibilityResult(
                    criterion="work_mode",
                    status="compatible" if compatible else "incompatible",
                    confidence=1.0,
                    reasonCode=("work_mode_accepted" if compatible else "work_mode_not_accepted"),
                )
            )

        if job.work_mode == "remote" or job.location is None:
            results.append(
                CompatibilityResult(
                    criterion="location",
                    status="not_applicable",
                    confidence=1.0,
                    reasonCode=(
                        "remote_job_has_no_location_constraint"
                        if job.work_mode == "remote"
                        else "job_location_not_specified"
                    ),
                )
            )
        elif not preferences.accepted_locations:
            results.append(
                CompatibilityResult(
                    criterion="location",
                    status="unknown",
                    confidence=0.0,
                    reasonCode="candidate_location_preference_missing",
                )
            )
        else:
            location_matches = any(
                MatchingFacade._token_overlap(job.location, location) == 1.0
                for location in preferences.accepted_locations
            )
            if location_matches or preferences.willing_to_relocate is True:
                results.append(
                    CompatibilityResult(
                        criterion="location",
                        status="compatible",
                        confidence=1.0,
                        reasonCode=(
                            "location_accepted" if location_matches else "candidate_willing_to_relocate"
                        ),
                    )
                )
            elif preferences.willing_to_relocate is False:
                results.append(
                    CompatibilityResult(
                        criterion="location",
                        status="incompatible",
                        confidence=1.0,
                        reasonCode="location_not_accepted_and_no_relocation",
                    )
                )
            else:
                results.append(
                    CompatibilityResult(
                        criterion="location",
                        status="unknown",
                        confidence=0.5,
                        reasonCode="relocation_preference_missing",
                    )
                )
        return results

    @staticmethod
    def _compatibility_status(results: list[CompatibilityResult]) -> str:
        statuses = {item.status for item in results}
        if "incompatible" in statuses:
            return "incompatible"
        if "unknown" in statuses:
            return "unknown"
        if "compatible" in statuses:
            return "compatible"
        return "not_applicable"

    @staticmethod
    def _unknown_semantic(policy_weight: float, warning: str) -> tuple[FactorResult, str]:
        return (
            FactorResult(
                factor="semantic",
                status="unknown",
                reliability=0.0,
                policyWeight=policy_weight,
                effectiveWeight=0.0,
                warningCode=warning,
            ),
            warning,
        )

    @staticmethod
    def _apply_effective_weights(factors: list[FactorResult]) -> None:
        """Share weight among the independent factors only.

        Category factors are slices of requirement coverage, so they are
        reported but never added to the weighted sum (see ``_SCORING_FACTORS``).
        """
        scoring = [
            item
            for item in factors
            if item.status == "scored" and item.factor in _SCORING_FACTORS
        ]
        denominator = sum(item.policy_weight * item.reliability for item in scoring)
        scoring_ids = {id(item) for item in scoring}
        for item in factors:
            item.effective_weight = (
                item.policy_weight * item.reliability / denominator
                if denominator and id(item) in scoring_ids
                else 0.0
            )

    @staticmethod
    def _suitability(factors: list[FactorResult]) -> float | None:
        scored = [item for item in factors if item.status == "scored" and item.raw_score is not None]
        if not scored:
            return None
        return sum(item.effective_weight * item.raw_score for item in scored if item.raw_score is not None)

    @staticmethod
    def _profile_match(factors: list[FactorResult]) -> tuple[float | None, str | None]:
        """How close this profile reads to this posting, as a published metric.

        Read, never recomputed: this is the semantic factor's own score, so the
        published number and ``factorResults`` cannot disagree, and publishing
        it costs no extra model call.  Deliberately not blended with requirement
        coverage - blending pulls the distribution away from the range that
        makes it comparable - and deliberately not gated on eligibility, so a
        rejected pair still carries one.

        Returns ``(None, None)`` only where the semantic factor did not score,
        which is the ``_unknown_semantic`` path and already warns for itself.
        """
        score = next(
            (
                item.raw_score
                for item in factors
                if item.factor == "semantic" and item.status == "scored"
            ),
            None,
        )
        if score is None:
            return None, None
        if score < _PROFILE_MATCH_P25:
            return score, "below_typical"
        if score < _PROFILE_MATCH_P75:
            return score, "typical"
        return score, "above_typical"

    @staticmethod
    def _score_provenance(
        requirements: list[RequirementResult], factors: list[FactorResult]
    ) -> ScoreProvenance:
        scored_factors = [item.factor for item in factors if item.status == "scored"]
        supported = [item for item in requirements if item.reason_code != "requirement_evaluator_unsupported"]
        scored_requirements = [item for item in supported if item.score is not None]
        if scored_factors == ["semantic"]:
            mode = "semantic_only_estimated"
        elif scored_factors:
            mode = "requirement_aware"
        else:
            mode = "unavailable"
        return ScoreProvenance(
            mode=mode,
            scoredFactors=scored_factors,
            supportedRequirementCount=len(supported),
            scoredRequirementCount=len(scored_requirements),
            unknownRequirementCount=sum(item.status == "unknown" for item in requirements),
            totalRequirementCount=len(requirements),
            requirementCoverage=next(
                (
                    item.raw_score
                    for item in factors
                    if item.factor == "requirement_coverage" and item.status == "scored"
                ),
                None,
            ),
            factorContributions={
                item.factor: item.effective_weight * (item.raw_score or 0.0)
                for item in factors
                if item.status == "scored" and item.raw_score is not None
            },
        )

    @staticmethod
    def _decision(
        eligibility: str, suitability: float | None, factors: list[FactorResult]
    ) -> tuple[str, str]:
        if eligibility == "ineligible":
            return "assessed", "not_eligible"
        if eligibility == "review_required":
            return "abstained", "review_required"
        reliability = sum(item.reliability for item in factors if item.status == "scored")
        if suitability is None or reliability < 0.60:
            return "abstained", "insufficient_evidence"
        return "assessed", "strong_fit" if suitability >= 0.80 else "partial_fit"


@lru_cache
def get_matching_facade() -> MatchingFacade:
    return MatchingFacade()



def canonical_job_from_description(
    parsed: CanonicalJobDescription,
    *,
    job_id: str,
    job_version_id: str | None = None,
) -> CanonicalJob:
    """Public adapter from canonical JD storage into the matching contract."""
    job = job_description_to_matching_job(parsed, job_id=job_id)
    return job.model_copy(update={"job_version_id": job_version_id})


async def evaluate_match(payload: MatchRequest, *, user_id: str | None = None) -> MatchResult:
    """Public async matching entry point for other business modules.

    Cached by request, so every interview session for the same CV and JD is
    planned from the same match.
    """
    from src.modules.matching.application.match_cache import cached_match

    # The interview planner's own run; reuses a run when a caller already opened one.
    owns_run = run_tracking.active_run() is None
    with run_tracking.match_run(
        "planner",
        user_id=user_id,
        resume_id=payload.resume.resume_id,
        job_id=payload.job.job_id,
        reuse_active=True,
    ):
        if owns_run:
            run_tracking.emit(
                "match_requested",
                **run_tracking.request_fields("planner", payload.matching_policy, is_async=False),
            )
            run_tracking.emit("inputs_resolved", **run_tracking.inputs_fields(payload.resume, payload.job))
        try:
            result = await cached_match(payload, get_matching_facade().match_async)
        except Exception as exc:
            if owns_run:
                run_tracking.emit_match_failed(exc)
            raise
        if owns_run:
            run_tracking.emit_match_completed(result)
        return result
