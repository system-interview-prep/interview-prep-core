"""Metamorphic relations measured on the real corpus, through the real API.

Runs INSIDE the backend container. The matching path is the production one:
POST /api/v1/matching/match-ids, ParadeDB BM25, the same path that produced
BASELINE-B. Nothing here calls the facade in process, and nothing pins
``in_memory`` - a suite that scores with a different formula than production
tests a different system, which is the mistake that cost us BASELINE-A.

``/match-ids`` takes identifiers, not payloads, so a transformed input has to
exist as a row. Each relation clones the JD or the CV, mutates the clone's
``structured_data`` / ``parsed_data`` / ``raw_text``, matches against it, then
deletes the clone. Writing structured data directly keeps the non-deterministic
JD parser out of the measurement.

MR0 is the control: clone with NO mutation. A clone carries a new id, so its
cache key is new and the whole result is recomputed - unlike re-running the
same ids, which simply hits ``match_cache``. Any pair that moves under MR0 is
unstable on its own and is excluded from the other relations rather than being
reported as a violation.

Usage (inside the container):
    python scripts/eval/matching/metamorphic_corpus_v1.py --relation MR0 --limit 200 \
        --baseline /tmp/phase1/matching_results.csv \
        --checkpoint /tmp/phase1/checkpoint.json \
        --out /tmp/phase1/mr0.json
    python scripts/eval/matching/metamorphic_corpus_v1.py --cleanup
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
import uuid
from pathlib import Path

import requests
from sqlalchemy import text

from src.infrastructure.database import SessionFactory

BASE_URL = os.environ.get("MR_BASE_URL", "http://localhost:5000").rstrip("/")

# Every clone id starts with this, so an interrupted run can always be swept up.
CLONE_PREFIX = "mrx-"

RELATIONS = ("MR1", "MR2", "MR3", "MR4", "MR5", "MR6")
SELECTABLE = ("MR0",) + RELATIONS
JD_SIDE = {"MR0", "MR1", "MR2", "MR4"}   # MR0_CV is the CV-side control


# ----------------------------------------------------------------- auth / API
def login(session: requests.Session) -> None:
    token = os.environ.get("MR_ACCESS_TOKEN", "").strip()
    if token:
        session.headers["Authorization"] = f"Bearer {token}"
        return
    email = os.environ.get("BOOTSTRAP_ADMIN_EMAIL", "").strip()
    password = os.environ.get("BOOTSTRAP_ADMIN_PASSWORD", "").strip()
    if not email or not password:
        raise SystemExit("BOOTSTRAP_ADMIN_EMAIL/PASSWORD missing from the container environment")
    res = session.post(f"{BASE_URL}/auth/login", json={"email": email, "password": password}, timeout=30)
    res.raise_for_status()
    session.headers["Authorization"] = f"Bearer {res.json()['access_token']}"


# A relation is measured against whatever policy the run is testing, so the
# policy has to travel with the request rather than being baked in here.
# MR_MATCHING_POLICY carries it as JSON, e.g.
# {"semanticAggregation": "requirement_coverage"}.
MATCHING_POLICY = json.loads(os.environ.get("MR_MATCHING_POLICY", "") or "{}")


def match(session: requests.Session, cv_id: str, jd_id: str) -> tuple[int, dict]:
    body = {"candidateId": cv_id, "jobId": jd_id,
            "asyncProcessing": False, "recordFitHistory": False}
    if MATCHING_POLICY:
        body["matchingPolicy"] = MATCHING_POLICY
    res = session.post(
        f"{BASE_URL}/api/v1/matching/match-ids",
        json=body,
        timeout=300,
    )
    try:
        body = res.json()
    except ValueError:
        body = {}
    return res.status_code, body


# ------------------------------------------------------------------- cloning
async def clone_jd(src_id: str, mutate) -> str:
    """Copy a job posting, mutate the copy's requirements, return the new id."""
    new_id = CLONE_PREFIX + uuid.uuid4().hex
    async with SessionFactory() as db:
        row = (await db.execute(
            text("SELECT structured_data FROM job_descriptions WHERE id = :id"), {"id": src_id}
        )).mappings().one()
        data = copy.deepcopy(row["structured_data"])
        if isinstance(data, str):
            data = json.loads(data)
        data = mutate(data)
        # Column-by-column copy: SELECT * would collide on the primary key.
        cols = [r[0] for r in (await db.execute(text(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'job_descriptions' ORDER BY ordinal_position"
        ))).all()]
        assign = ", ".join(
            ":new_id" if c == "id" else
            "CAST(:sd AS jsonb)" if c == "structured_data" else c
            for c in cols
        )
        await db.execute(
            text(f"INSERT INTO job_descriptions ({', '.join(cols)}) "
                 f"SELECT {assign} FROM job_descriptions WHERE id = :src"),
            {"new_id": new_id, "sd": json.dumps(data, ensure_ascii=False), "src": src_id},
        )
        await db.commit()
    return new_id


async def clone_cv(src_id: str, mutate) -> str:
    """Copy a CV, mutate the copy's parsed data and text, return the new id."""
    new_id = CLONE_PREFIX + uuid.uuid4().hex
    async with SessionFactory() as db:
        row = (await db.execute(
            text("SELECT parsed_data, raw_text FROM user_cvs WHERE id = :id"), {"id": src_id}
        )).mappings().one()
        parsed = copy.deepcopy(row["parsed_data"])
        if isinstance(parsed, str):
            parsed = json.loads(parsed)
        parsed, raw_text = mutate(parsed, row["raw_text"] or "")
        cols = [r[0] for r in (await db.execute(text(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'user_cvs' ORDER BY ordinal_position"
        ))).all()]
        assign = ", ".join(
            ":new_id" if c == "id" else
            "CAST(:pd AS jsonb)" if c == "parsed_data" else
            ":rt" if c == "raw_text" else
            ":ck" if c == "checksum" else c  # (user_id, checksum) is UNIQUE
            for c in cols
        )
        await db.execute(
            text(f"INSERT INTO user_cvs ({', '.join(cols)}) "
                 f"SELECT {assign} FROM user_cvs WHERE id = :src"),
            {"new_id": new_id, "pd": json.dumps(parsed, ensure_ascii=False),
             "rt": raw_text, "ck": hashlib.sha256(new_id.encode()).hexdigest(), "src": src_id},
        )
        await db.commit()
    return new_id


async def requirement_labels(jd_id: str) -> dict[str, str]:
    """requirementId -> rawLabel for one posting.

    The match response carries requirement ids but not their text, and MR5
    needs the text to append it to a CV.
    """
    async with SessionFactory() as db:
        row = (await db.execute(
            text("SELECT structured_data FROM job_descriptions WHERE id = :id"), {"id": jd_id}
        )).mappings().one()
    data = row["structured_data"]
    if isinstance(data, str):
        data = json.loads(data)
    out: dict[str, str] = {}
    for item in data.get("requirements") or []:
        rid = str(item.get("requirementId") or "")
        label = (item.get("rawLabel") or "").strip()
        if rid and label:
            out[rid] = label
    return out


async def resume_evidence_texts(cv_id: str) -> list[str]:
    """Read parsed evidence text used by matching for a CV."""
    async with SessionFactory() as db:
        row = (await db.execute(
            text("SELECT parsed_data FROM user_cvs WHERE id = :id"), {"id": cv_id}
        )).mappings().one()
    data = row["parsed_data"]
    if isinstance(data, str):
        data = json.loads(data)
    return [
        str(item.get("text") or "")
        for item in data.get("evidence") or []
        if str(item.get("text") or "").strip()
    ]


async def resume_raw_text(cv_id: str) -> str:
    """Read raw CV text so MR5 can only promote a quote already in the CV."""
    async with SessionFactory() as db:
        row = (await db.execute(
            text("SELECT raw_text FROM user_cvs WHERE id = :id"), {"id": cv_id}
        )).mappings().one()
    return str(row["raw_text"] or "")


async def drop_clone(table: str, clone_id: str) -> None:
    async with SessionFactory() as db:
        await db.execute(text(f"DELETE FROM {table} WHERE id = :id"), {"id": clone_id})
        await db.commit()


async def sweep() -> dict:
    out = {}
    async with SessionFactory() as db:
        for table in ("job_descriptions", "user_cvs"):
            res = await db.execute(
                text(f"DELETE FROM {table} WHERE id LIKE :p"), {"p": CLONE_PREFIX + "%"}
            )
            out[table] = res.rowcount
        await db.commit()
    return out


# --------------------------------------------------------------- the mutations
def _requirements(data: dict) -> list:
    return data.get("requirements") or []


# Every mutator takes ``ctx``: {"control": <observed dict>, "labels": {...}}.
# MR4 and MR5 need to see what the pair is already doing; the others ignore it
# but keep the parameter so the driver can call them all the same way.

def mr0_jd(data, ctx):
    return data                                     # control: no change at all


def mr1_jd(data, ctx):
    reqs = _requirements(data)
    if len(reqs) < 2:
        raise Skip("fewer than two requirements, permutation is a no-op")
    rotated = reqs[1:] + reqs[:1]                   # deterministic permutation
    data["requirements"] = rotated
    return data


# Semantically unmeetable for any software CV. Several, so a measured effect
# cannot be an artefact of one string. They must NOT borrow words from the CV:
# that would make the requirement satisfiable and void the relation.
MR2_PROBES = (
    "Restoration of fifteenth-century Venetian Murano glass furnaces",
    "Taxonomic cataloguing of Antarctic benthic amphipods",
    "Professional oboe reed carving from Mediterranean cane",
    "Equine dental surgery for retired racehorses",
    "Archaeological decipherment of Minoan Linear A tablets",
    "Commercial salt harvesting from subsurface Europa brines",
)


def mr2_jd(data, ctx):
    reqs = _requirements(data)
    if not reqs:
        raise Skip("no requirement to copy a shape from")
    resume_text = " ".join(ctx.get("resume_evidence_texts") or []).casefold()
    resume_tokens = set(re.findall(r"[a-z0-9+#.]+", unicodedata.normalize("NFKD", resume_text)))
    candidates = []
    for probe_text in MR2_PROBES:
        tokens = set(re.findall(r"[a-z0-9+#.]+", unicodedata.normalize("NFKD", probe_text.casefold())))
        meaningful = {token for token in tokens if len(token) > 3}
        if not meaningful.intersection(resume_tokens):
            candidates.append(probe_text)
    if not candidates:
        raise Skip("no out-of-domain MR2 probe without CV vocabulary overlap")
    seed = hashlib.sha256(str(ctx.get("jd_id", "")).encode()).hexdigest()[:8]
    probe_text = candidates[int(seed, 16) % len(candidates)]
    probe = copy.deepcopy(reqs[0])
    probe["requirementId"] = "mr2-unsatisfiable"
    probe["priority"] = "preferred"
    probe["rawLabel"] = probe_text
    for key in ("concept", "atomicConcepts", "skill", "minimumExperienceMonths",
                "operator", "threshold", "groupOperator"):
        probe.pop(key, None)
    probe["kind"] = "other"
    data["requirements"] = reqs + [probe]
    return data


def mr4_jd(data, ctx):
    # Demote a must-have the control reports as FAILING. Demoting one that
    # already passes relieves no gate, so the relation could not be violated
    # and the pair would carry no evidence either way.
    failing = set(ctx.get("control", {}).get("failed_must_have") or [])
    if not failing:
        raise Skip("no failing must_have: demoting one would relieve no gate")
    reqs = _requirements(data)
    idx = next((i for i, r in enumerate(reqs)
                if r.get("priority") == "must_have"
                and str(r.get("requirementId")) in failing), None)
    if idx is None:
        raise Skip("the failing must_have is not in this posting's requirement list")
    reqs[idx] = {**reqs[idx], "priority": "preferred"}
    data["requirements"] = reqs
    return data


def mr3_cv(parsed, raw_text, ctx):
    skills = parsed.get("skills") or []
    if not skills:
        raise Skip("CV has no skill entry to duplicate")
    dup = copy.deepcopy(skills[0])
    dup["claimId"] = str(dup.get("claimId", "claim")) + "-mr3-dup"
    parsed["skills"] = skills + [dup]
    return parsed, raw_text


def mr5_cv(parsed, raw_text, ctx):
    # Add a synthetic, explicitly target-scoped span to the structured CV
    # evidence index. MR5_CONTROL uses the same empty raw-text condition, so
    # targeted reparse cannot introduce unrelated changes between the pair.
    unmet = [r for r in (ctx.get("control", {}).get("requirements") or [])
             if r.get("status") == "not_met"]
    if not unmet:
        raise Skip("no requirement is not_met: there is nothing to evidence")
    labels = ctx.get("labels") or {}
    target = next((r for r in unmet if labels.get(str(r.get("id")))), None)
    if target is None:
        raise Skip("no text available for any unmet requirement")
    existing = parsed.get("evidence") or []
    if not existing:
        raise Skip("CV carries no evidence records to extend")
    sample = existing[0]
    target_id = str(target["id"])
    ctx["mr5_target_id"] = target_id
    quote = f"I have directly performed: {labels[target_id]}"
    start = max((int(item.get("charEnd") or 0) for item in existing), default=0) + 1
    end = start + len(quote)
    parsed["evidence"] = existing + [{
        "evidenceId": "ev-mr5-" + hashlib.sha256((target_id + quote).encode()).hexdigest()[:12],
        "text": quote,
        "charStart": start,
        "charEnd": end,
        "page": sample.get("page", 1),
        "section": "raw_text_llm_retrieval",
        "documentId": sample.get("documentId"),
        "documentSha256": sample.get("documentSha256"),
        "evidenceSource": sample.get("evidenceSource", "document"),
        "sourceBlockId": f"matching-requirement:{target_id}",
        "readingOrder": max((e.get("readingOrder") or 0) for e in existing) + 1,
        "boundingBox": None,
        "sourceRequirementId": None,
    }]
    return parsed, ""


def mr5_control_cv(parsed, raw_text, ctx):
    """Matched MR5 control: same canonical evidence, with raw-text recovery off."""
    return parsed, ""


def mr6_cv(parsed, raw_text, ctx):
    """Change CV letter case only and keep character offsets stable."""
    for claim in parsed.get("skills") or []:
        if isinstance(claim, dict):
            if isinstance(claim.get("rawLabel"), str):
                claim["rawLabel"] = claim["rawLabel"].lower()
            concept = claim.get("concept")
            if isinstance(concept, dict) and isinstance(concept.get("label"), str):
                concept["label"] = concept["label"].lower()
    for item in parsed.get("careerClassifications") or []:
        if isinstance(item, dict) and isinstance(item.get("label"), str):
            item["label"] = item["label"].lower()
    for project in parsed.get("projects") or []:
        if isinstance(project, dict):
            for key in ("name", "description"):
                if isinstance(project.get(key), str):
                    project[key] = project[key].lower()
    for employment in parsed.get("employment") or []:
        if not isinstance(employment, dict):
            continue
        if isinstance(employment.get("responsibilities"), list):
            employment["responsibilities"] = [
                value.lower() if isinstance(value, str) else value
                for value in employment["responsibilities"]
            ]
        for achievement in employment.get("achievements") or []:
            if isinstance(achievement, dict) and isinstance(achievement.get("text"), str):
                achievement["text"] = achievement["text"].lower()
    for span in parsed.get("evidence") or []:
        if isinstance(span, dict) and isinstance(span.get("text"), str):
            span["text"] = span["text"].lower()
    return parsed, raw_text.lower()


class Skip(Exception):
    """This pair cannot carry this relation; not a violation."""


def mr0_cv(parsed, raw_text, ctx):
    return parsed, raw_text                     # control for the CV side


JD_MUTATORS = {"MR0": mr0_jd, "MR1": mr1_jd, "MR2": mr2_jd, "MR4": mr4_jd}
CV_MUTATORS = {
    "MR0_CV": mr0_cv, "MR3": mr3_cv, "MR5": mr5_cv,
    "MR5_CONTROL": mr5_control_cv, "MR6": mr6_cv,
}


# -------------------------------------------------------------- the relations
def centesimal(v):
    return None if v is None else round(float(v) * 100, 4)


def observed(body: dict) -> dict:
    reqs = body.get("requirementResults") or []
    factors = {f.get("factor"): f for f in (body.get("factorResults") or [])}
    cov = factors.get("requirement_coverage") or {}
    return {
        "eligibility": body.get("eligibility"),
        "decision": body.get("decision"),
        "fit_band": body.get("fitBand"),
        "diagnostic": centesimal(body.get("diagnosticScore")),
        "suitability": centesimal(body.get("suitabilityScore")),
        "profile_match": centesimal(body.get("profileMatchScore")),
        "requirement_count": len(reqs),
        "not_met": sum(1 for r in reqs if r.get("status") == "not_met"),
        "unknown": sum(1 for r in reqs if r.get("status") == "unknown"),
        "failed_must_have": sorted(body.get("failedMustHaveRequirements") or []),
        "coverage": centesimal(cov.get("rawScore")),
        # Per-requirement status, so a mutation can be aimed at what
        # this pair is actually doing instead of chosen blind.
        "requirements": [
            {
                "id": r.get("requirementId"),
                "status": r.get("status"),
                "score": r.get("score"),
                "reason": r.get("reasonCode"),
                "score": r.get("score"),
                "evidence_refs": r.get("evidenceRefs") or [],
                "candidate_refs": [
                    item.get("evidenceRef")
                    for item in (r.get("retrievalCandidates") or [])
                    if item.get("evidenceRef")
                ],
            }
            for r in reqs
        ],
    }


def from_baseline(row: dict) -> dict:
    def num(key):
        v = row.get(key)
        try:
            return round(float(v), 4)
        except (TypeError, ValueError):
            return None
    factors = {}
    try:
        factors = json.loads(row.get("factor_scores") or "{}")
    except ValueError:
        pass
    cov = factors.get("requirement_coverage")
    return {
        "eligibility": row.get("eligibility") or None,
        "decision": row.get("decision") or None,
        "fit_band": row.get("fit_band") or None,
        "diagnostic": num("diagnostic_score"),
        "suitability": num("suitability_score"),
        "profile_match": num("profile_match_score"),
        "requirement_count": int(float(row["requirement_count"])) if row.get("requirement_count") else None,
        "not_met": None,                       # not published per-pair in the CSV
        "unknown": int(float(row["unknown_requirement_count"])) if row.get("unknown_requirement_count") else None,
        "failed_must_have": None,              # only the count is in the CSV
        "coverage": None if cov is None else round(float(cov), 4),
    }


ORDER = {"ineligible": 0, "review_required": 1, "eligible": 2}
EPS = 1e-6


# Relations that assert "nothing changed". For these, an inert mutation is the
# property holding, not the test failing to bite.
INVARIANCE = {"MR0", "MR0_CV", "MR1", "MR6"}

MONITORED = ("eligibility", "decision", "fit_band", "diagnostic", "suitability",
             "profile_match", "requirement_count", "not_met", "unknown", "coverage")


def inert(before: dict, after: dict) -> bool:
    """True when the mutation moved nothing this harness can observe."""
    for field in MONITORED:
        a, b = before.get(field), after.get(field)
        if a is None or b is None:
            continue
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if abs(a - b) > EPS:
                return False
        elif a != b:
            return False
    return before.get("failed_must_have") == after.get("failed_must_have")


def vacuity(relation: str, before: dict, after: dict) -> str | None:
    """Why this pair could not have violated the relation, or None.

    A relation that cannot be violated carries no evidence either way, so it is
    reported apart from the passes rather than inflating them.
    """
    if relation in INVARIANCE:
        return None
    if relation == "MR2":
        if (before.get("requirement_count") is not None
                and after.get("requirement_count") == before.get("requirement_count")):
            return "injected requirement never reached evaluation"
    if relation == "MR4":
        if not before.get("failed_must_have"):
            return "no failing must_have, so demoting one relieves no gate"
    if relation == "MR5":
        cov = before.get("coverage")
        if cov is not None and cov >= 100.0 - EPS:
            return "coverage already complete, it cannot rise"
    if inert(before, after):
        return "mutation moved nothing observable"
    return None


# Which part of the system each observed field belongs to. A relation asserted
# on a composite says that something broke without saying what: measured on
# MR2, four of five violations moved `coverage` while the semantic half stayed
# put, and a whole phase was scoped against the wrong half because nobody had
# decomposed it. Reporting the component with the clause is what makes the next
# plan aim at the right place.
COMPONENT = {
    "coverage": "requirement_coverage",
    "profile_match": "semantic",
    "unknown": "requirement_status",
    "requirement_count": "jd_parser",
    "failed_must_have": "eligibility_gate",
    "eligibility": "decision",
    "decision": "decision",
    "fit_band": "decision",
    "diagnostic": "composite",
    "suitability": "composite",
}


def component_of(field: str) -> str:
    return COMPONENT.get(field, "other")


def judge(relation: str, before: dict, after: dict) -> list[str]:
    """Return the list of broken clauses; empty means the relation held.

    Each clause is prefixed with the component it belongs to, so a violation
    names the half of the system that moved rather than only the number that
    came out of it.
    """
    bad = []

    def note(field, message):
        bad.append(f"[{component_of(field)}] {message}")

    def same(field, tol=EPS):
        a, b = before.get(field), after.get(field)
        if a is None or b is None:
            return
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if abs(a - b) > tol:
                note(field, f"{field}: {a} -> {b}")
        elif a != b:
            note(field, f"{field}: {a!r} -> {b!r}")

    def not_above(field, tol=EPS):
        a, b = before.get(field), after.get(field)
        if a is None or b is None:
            return
        if b > a + tol:
            note(field, f"{field} increased: {a} -> {b}")

    def not_below(field, tol=EPS):
        a, b = before.get(field), after.get(field)
        if a is None or b is None:
            return
        if b < a - tol:
            note(field, f"{field} decreased: {a} -> {b}")

    if relation in ("MR0", "MR1"):
        for f in ("eligibility", "decision", "fit_band", "diagnostic", "suitability",
                  "profile_match", "requirement_count", "unknown", "coverage"):
            same(f)
        if before.get("failed_must_have") is not None and after.get("failed_must_have") is not None:
            if before["failed_must_have"] != after["failed_must_have"]:
                note("failed_must_have", "failed_must_have set changed")
    elif relation in ("MR2", "MR3"):
        # The composite and the two halves that feed it. Asserting only the
        # composite is what hid, for a whole phase, that the semantic half was
        # responsible for one violation in five.
        not_above("suitability")
        not_above("diagnostic")
        not_above("coverage")
        not_above("profile_match")
        if before.get("eligibility") and after.get("eligibility"):
            if ORDER[after["eligibility"]] > ORDER[before["eligibility"]]:
                note("eligibility",
                     f"eligibility improved: {before['eligibility']} -> {after['eligibility']}")
    elif relation == "MR4":
        if before.get("eligibility") and after.get("eligibility"):
            if ORDER[after["eligibility"]] < ORDER[before["eligibility"]]:
                note("eligibility",
                     f"eligibility worsened: {before['eligibility']} -> {after['eligibility']}")
    elif relation == "MR5":
        # MR5 adds evidence for one selected unmet requirement. Other
        # requirements may be re-ranked by retrieval, so aggregate coverage
        # is not the relation under test. Compare only the target requirement.
        target_id = before.get("target_requirement_id") or after.get("target_requirement_id")
        before_req = next((r for r in before.get("requirements", [])
                           if str(r.get("id")) == str(target_id)), None)
        after_req = next((r for r in after.get("requirements", [])
                          if str(r.get("id")) == str(target_id)), None)
        if before_req is None or after_req is None:
            note("unknown", f"target requirement {target_id!r} missing from response")
        else:
            status_order = {"not_met": 0, "unknown": 1, "not_applicable": 0,
                            "met": 2}
            a = status_order.get(before_req.get("status"))
            b = status_order.get(after_req.get("status"))
            if a is not None and b is not None and b < a:
                note("unknown", f"target status worsened: {before_req.get('status')} -> {after_req.get('status')}")
            try:
                score_before = float(before_req.get("score"))
                score_after = float(after_req.get("score"))
            except (TypeError, ValueError):
                pass
            else:
                if score_after < score_before - EPS:
                    note("requirement_status", f"target score decreased: {score_before} -> {score_after}")
    elif relation == "MR6":
        same("profile_match")
    return bad


# ------------------------------------------------------------------ the driver
def pick(rows: list[dict], limit: int, seed: int) -> list[dict]:
    """Stratify by verdict so the sample is not all one outcome."""
    buckets: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        buckets.setdefault(r.get("eligibility") or "?", []).append(r)
    rng = random.Random(seed)
    for v in buckets.values():
        rng.shuffle(v)
    out, i = [], 0
    while len(out) < limit and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(out) < limit:
                out.append(buckets[key].pop())
        i += 1
        if i > limit * 4:
            break
    return out


async def measure(session, relation, cv_id, jd_id, ctx=None):
    """Match one pair through a clone. Returns (observed, status_code, detail)."""
    table = "job_descriptions" if relation in JD_SIDE else "user_cvs"
    clone_id = None
    try:
        if relation in JD_SIDE:
            mutate = JD_MUTATORS[relation]
            clone_id = await clone_jd(jd_id, lambda d: mutate(d, ctx or {}))
            code, body = match(session, cv_id, clone_id)
        else:
            mutate = CV_MUTATORS[relation]
            clone_id = await clone_cv(cv_id, lambda p, t: mutate(p, t, ctx or {}))
            code, body = match(session, clone_id, jd_id)
        if code != 200:
            return None, code, str(body)[:300]
        result = observed(body)
        if relation == "MR5":
            result["target_requirement_id"] = (ctx or {}).get("mr5_target_id")
        return result, code, None
    finally:
        if clone_id:
            try:
                await drop_clone(table, clone_id)
            except Exception as err:               # noqa: BLE001
                print(f"!! clone {clone_id} not deleted: {err}", flush=True)


async def run(limit: int, baseline: Path, checkpoint: Path, out: Path, seed: int,
              relations: tuple[str, ...]):
    cp = json.loads(checkpoint.read_text(encoding="utf-8"))
    with open(baseline, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    sample = pick(rows, limit, seed)          # the baseline is used ONLY to sample

    session = requests.Session()
    session.headers["User-Agent"] = "metamorphic-corpus/2.0"
    login(session)

    tally = {r: {"held": 0, "vacuous": 0, "violations": 0, "skipped": 0, "errors": 0,
                 "unstable": 0,
                 "violations_by_component": {}}
             for r in relations}
    records = []
    started = time.time()
    for n, row in enumerate(sample, 1):
        pair_id = row["pair_id"]
        cv_id = cp["cv_ids"][row["cv_id"]]
        jd_id = cp["jd_ids"][f"published:{row['jd_id']}"]

        # One control per side, measured in this same run.
        # Grouped by side, each under its own control. Cloning a CV perturbs
        # the BM25 corpus (ParadeDB keeps deleted rows until vacuum), so a CV
        # clone must never sit between a JD control and the JD relations it is
        # the control for.
        for side, default_ctrl in (("jd", "MR0"), ("cv", "MR0_CV")):
            group = [r for r in relations
                     if (r in JD_SIDE) == (side == "jd")]
            if not group:
                continue
            ctrl = "MR5_CONTROL" if side == "cv" and "MR5" in group else default_ctrl
            try:
                before, _, detail = await measure(session, ctrl, cv_id, jd_id)
            except Exception as err:                    # noqa: BLE001
                before, detail = None, f"{type(err).__name__}: {err}"[:300]
            if before is None:
                records.append({"pair_id": pair_id, "relation": f"control:{side}",
                                "outcome": "error", "detail": detail})
                for relation in group:
                    tally[relation]["errors"] += 1
                continue

            # What the control saw, so a mutation can be aimed rather than guessed.
            ctx = {"control": before, "jd_id": jd_id,
                   "labels": await requirement_labels(jd_id),
                   "resume_evidence_texts": await resume_evidence_texts(cv_id),
                   "raw_text": await resume_raw_text(cv_id)}
            for relation in group:
                if relation == "MR5":
                    try:
                        repeated_control, _, repeat_detail = await measure(
                            session, "MR5_CONTROL", cv_id, jd_id
                        )
                    except Exception as err:  # noqa: BLE001
                        repeated_control = None
                        repeat_detail = f"{type(err).__name__}: {err}"[:300]
                    if repeated_control is None:
                        tally[relation]["errors"] += 1
                        records.append({"pair_id": pair_id, "relation": relation,
                                        "outcome": "error", "detail": repeat_detail})
                        continue
                    if repeated_control != before:
                        tally[relation]["unstable"] += 1
                        records.append({"pair_id": pair_id, "relation": relation,
                                        "outcome": "unstable_control",
                                        "before": before, "repeat_control": repeated_control})
                        continue
                try:
                    after, code, detail = await measure(
                        session, relation, cv_id, jd_id, ctx)
                except Skip as why:
                    tally[relation]["skipped"] += 1
                    records.append({"pair_id": pair_id, "relation": relation,
                                    "outcome": "skipped", "why": str(why)})
                    continue
                except Exception as err:                # noqa: BLE001
                    tally[relation]["errors"] += 1
                    records.append({"pair_id": pair_id, "relation": relation,
                                    "outcome": "error",
                                    "detail": f"{type(err).__name__}: {err}"[:300]})
                    continue
                if after is None:
                    tally[relation]["errors"] += 1
                    records.append({"pair_id": pair_id, "relation": relation,
                                    "outcome": "error", "status_code": code,
                                    "detail": detail})
                    continue
                bad = judge(relation, before, after)
                if bad:
                    tally[relation]["violations"] += 1
                    # A pair is counted once per component it broke, so the
                    # summary says where to aim rather than only how many.
                    for component in {c.split("]")[0].lstrip("[") for c in bad}:
                        by = tally[relation]["violations_by_component"]
                        by[component] = by.get(component, 0) + 1
                    records.append({"pair_id": pair_id, "relation": relation,
                                    "outcome": "violation", "broken": bad,
                                    "before": before, "after": after})
                else:
                    why = vacuity(relation, before, after)
                    if why:
                        # Held, but it could not have done otherwise: report it
                        # apart from the passes so the suite is not read as
                        # stronger evidence than it is.
                        tally[relation]["vacuous"] += 1
                        records.append({"pair_id": pair_id, "relation": relation,
                                        "outcome": "held_vacuously", "why": why})
                    else:
                        tally[relation]["held"] += 1

        if n % 5 == 0 or n == len(sample):
            rate = (time.time() - started) / n
            line = "  ".join(
                f"{r}:{t['held']}/{t['vacuous']}/{t['violations']}"
                + (("[" + ",".join(f"{k}={v}" for k, v in sorted(t["violations_by_component"].items())) + "]")
                   if t["violations_by_component"] else "")
                for r, t in tally.items()
            )
            print(f"  {n}/{len(sample)}  held/vacuous/viol  {line}  {rate:.1f}s/pair", flush=True)

    summary = {"n": len(sample), "relations": tally, "seed": seed,
               "seconds": round(time.time() - started, 1),
               "control": "identity clone measured in the same run, per side, no cross-side interleaving; MR5 compares the targeted requirement and repeats its matched empty-raw-text control, excluding unstable pairs"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "records": records},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--relation", choices=SELECTABLE, action="append",
                    help="repeatable; default is every relation")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--baseline", default="/tmp/phase1/matching_results.csv")
    ap.add_argument("--checkpoint", default="/tmp/phase1/checkpoint.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cleanup", action="store_true")
    args = ap.parse_args()

    if args.cleanup:
        print(json.dumps(asyncio.run(sweep()), ensure_ascii=False))
        return 0
    relations = tuple(args.relation or RELATIONS)
    out = Path(args.out or "/tmp/phase1/metamorphic.json")
    asyncio.run(run(args.limit, Path(args.baseline), Path(args.checkpoint),
                    out, args.seed, relations))
    return 0


if __name__ == "__main__":
    sys.exit(main())
