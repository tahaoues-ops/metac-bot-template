"""
Forecaster stage: N forecasters (spread across model families) run in parallel.

forecasting.mode = two_step (default, after Panshul42's Q2-2025 winning bot):
  1. OUTSIDE VIEW: each model family forecasts from the historical research only
     (source analysis, reference classes, timeframe).
  2. INSIDE VIEW: each forecaster starts from an outside view (with cross_pollinate, the one
     written by the NEXT model family: claude <- gpt <- gemini <- claude) and adjusts for the
     full research with an evidence-strength scale and a final checklist.
forecasting.mode = one_step: a single draft with the (a)-(h) template.

Then for every forecaster:
  * code checks: format (with retries), arithmetic, unverified facts, consistency,
  * optional (critique.enabled) rounds of: critic review -> structured response.
"""
from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field

from advanced_bot import llm
from advanced_bot.checks import (
    FormatError,
    arithmetic_issues,
    consistency_issue,
    extract_json,
    parse_and_validate,
    unverified_claims,
    validate_percentile_values,
)
from advanced_bot.config import Config
from advanced_bot.llm import RunContext
from advanced_bot.mixture import mixture_percentiles, mixture_summary, parse_mixture, time_to_event_probability
from advanced_bot.question_view import PERCENTILES, QuestionView

logger = logging.getLogger(__name__)


@dataclass
class ForecasterSlot:
    member: str
    model: str
    sample: int


@dataclass
class MemberRun:
    member: str
    model: str
    sample: int
    prediction: dict
    reasoning: str
    stages: list[dict] = field(default_factory=list)   # [{stage, text, prediction}]
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class OutsideView:
    member: str
    model: str
    text: str
    prediction: dict


def forecaster_slots(cfg: Config) -> list[ForecasterSlot]:
    """total_forecasters spread round-robin over members: 5 over 3 members -> 2,2,1."""
    members = cfg.get_path("ensemble.members")
    total = int(cfg.get_path("ensemble.total_forecasters"))
    slots, counts = [], {}
    for i in range(total):
        m = members[i % len(members)]
        counts[m["name"]] = counts.get(m["name"], 0) + 1
        slots.append(ForecasterSlot(member=m["name"], model=m["model"], sample=counts[m["name"]]))
    return slots


# ============================================================================ prompts


def _answer_format(qv: QuestionView, cfg: Config, structured: bool) -> str:
    mix_numeric = cfg.get_path("mixture.numeric") and qv.is_continuous
    tte = cfg.get_path("mixture.binary_time_to_event") and qv.kind == "binary"
    anchor = ""
    if structured and qv.kind == "binary":
        anchor = ('  "base_rate": <your outside-view probability, 0-100>,\n'
                  '  "evidence_direction": "up" | "down" | "neutral",   // how the specific evidence moves you from the base rate\n')
    elif structured and qv.is_continuous:
        sq = "YYYY-MM-DD" if qv.kind == "date" else "<number>"
        anchor = (f'  "status_quo_value": {sq},   // outcome if nothing changes\n'
                  '  "evidence_direction": "up" | "down" | "neutral",\n')

    if qv.kind == "binary" and tte:
        return (
            "End with a JSON block:\n```json\n{\n" + anchor +
            '  "time_to_event": {\n'
            '    "p_never": <probability (0-1) the event never happens in the foreseeable future>,\n'
            '    "scenarios": [ {"name": "...", "weight": <w>, "distribution": "lognormal"|"normal"|"student_t",\n'
            '                    "params": {...}} ]   // 1-4 scenarios for WHEN it happens, in DAYS FROM TODAY\n'
            "  }\n}\n```\n"
            "Params: normal {mean, sd}; lognormal {median, sigma}; student_t {loc, scale, df}. "
            "Code computes P(event before the resolution date) from this."
        )
    if qv.kind == "binary":
        return "End with a JSON block:\n```json\n{\n" + anchor + '  "probability": <0-100>\n}\n```'
    if qv.kind == "multiple_choice":
        opts = ", ".join(f'"{o}": <pct>' for o in qv.options)
        return ("End with a JSON block (percentages for EVERY option, each at least 1, summing to 100):\n"
                "```json\n{\n" + anchor + f'  "probabilities": {{{opts}}}\n}}\n```')
    unit = "days from today" if qv.kind == "date" else "question units"
    if mix_numeric:
        return (
            "End with a JSON block describing 1-4 scenarios; code turns it into percentiles:\n```json\n{\n" + anchor +
            '  "mixture": [ {"name": "...", "weight": <w>, "distribution": "normal"|"lognormal"|"student_t",\n'
            '                "params": {...}} ]\n}\n```\n'
            f"Params are in {unit}: normal {{mean, sd}}; lognormal {{median, sigma}} (sigma = sd of log); "
            "student_t {loc, scale, df}. Use wide tails: unknown unknowns are common."
        )
    keys = ", ".join(f'"{p:g}": <value>' for p in PERCENTILES)
    fmt = "YYYY-MM-DD dates" if qv.kind == "date" else "plain numbers (no units, no scientific notation)"
    return (
        "End with a JSON block with all 15 percentiles as " + fmt + ", strictly increasing:\n"
        "```json\n{\n" + anchor + f'  "percentiles": {{{keys}}}\n}}\n```\n'
        "Respect the bounds: a CLOSED bound can never be crossed. Set wide 0.1/99.9 tails."
    )


def draft_prompt(qv: QuestionView, cfg: Config, research: str, today: str, notes: str) -> str:
    structured = cfg.get_path("prompt_style") == "structured"
    header = qv.prompt_block(today)
    if not structured:
        return (
            f"You are an expert forecaster.\n\n{header}\n\nResearch:\n{research}\n\n{notes}"
            f"Give a short rationale, then your forecast.\n{_answer_format(qv, cfg, False)}"
        )
    low_high = ("(f) A scenario that leads to NO.\n(g) A scenario that leads to YES."
                if qv.kind == "binary" else
                "(f) A plausible scenario producing a LOW outcome.\n(g) A plausible scenario producing a HIGH outcome."
                if qv.is_continuous else
                "(f) A scenario producing an unexpected option.\n(g) A scenario that strongly favors the current leader.")
    return f"""You are a professional superforecaster. Forecast the question below.

{header}

Research report (cite facts by their [n] numbers; do not introduce facts that are not in the research,
and if you rely on your own background knowledge, label it clearly as "(background knowledge)"):
{research}

{notes}Write your reasoning with these headed sections:
(a) Time until resolution.
(b) Outside view: the historical base rate for this kind of event (show the reference class and the count).
(c) Status quo: what happens if nothing changes.
(d) Trend continuation: what happens if current trends continue.
(e) Experts and markets: what forecasters, prediction markets and experts expect.
{low_high}
(h) Forecast: weigh the above, starting from the outside view and adjusting for specific evidence.
Good forecasters respect the status quo, avoid overconfidence, and leave probability for surprises.

{checklist(qv)}
{_answer_format(qv, cfg, True)}"""


def checklist(qv: QuestionView) -> str:
    """Panshul42's pre-submission checklist."""
    if qv.kind == "binary":
        consistency = '"<your probability> out of 100 times, <the resolution criteria> happens." Does that read right?'
    elif qv.kind == "multiple_choice":
        consistency = '"In 100 runs of the world, <top option> wins about <its %> times." Does that read right?'
    else:
        consistency = '"I would be surprised (1 in 10) if the outcome fell outside <P5>-<P95>." Is that true?'
    return f"""Before the final answer, write this short checklist (one line each) and fix any mistake it finds:
1. Restate the question and resolution criteria in under 30 words, with the exact time window
   (bait-and-switch misreadings are common and costly).
2. The outside-view baseline. Is your forecast still rooted in it? If not, why is now really different?
3. Consistency: {consistency}
4. The 3-5 pieces of evidence that drive your forecast, under 20 words each. Is each one really in
   the research and true? Do not let the forecast hang on flimsy evidence.
5. Blind spot: the one scenario most likely to make this forecast look silly, and how it shifts you.
6. Status quo: the world usually changes slowly. Given the volatility and the time left, should you
   nudge toward the status quo outcome?"""


EVIDENCE_SCALE = """Evidence weighing scale:
- STRONG (can justify large shifts): several independent, reliable, identifiable sources agree;
  a clearly established causal mechanism; structural or institutional factors that are hard to change.
- MODERATE (moderate shifts): one reliable, identifiable source with a clear method; indirect but
  logical causal links; similar historical patterns with differences; current trends with momentum.
- WEAK (small shifts): anecdotes; speculation; thin historical parallels; short-term or volatile indicators."""


def outside_view_prompt(qv: QuestionView, cfg: Config, historical: str, today: str) -> str:
    return f"""You are a professional superforecaster. Your task now is ONLY the OUTSIDE VIEW: a baseline
forecast from history and reference classes. A colleague will adjust it for current news later.

{qv.prompt_block(today)}

Historical research (cite facts by their [n] numbers; label anything else "(background knowledge)").
It comes from the internet, so keep healthy skepticism:
{historical}

Write your analysis with these headed sections:
(a) Source analysis: one line per important source: what it says, its quality and date, and whether
    it is fact or opinion. Only weigh opinions of identifiable experts or institutions.
(b) Reference classes: name a few candidate reference classes, judge how well each fits this
    question, and pick the best. Show the counts (e.g. "4 of 20 cases").
(c) Timeframe: how long until resolution, and what happened over similar windows in the past.
(d) Justification: combine the above into an outside-view forecast. Ignore this week's news.

Calibration: aim for the true probability, neither hedged nor overconfident. Tie your number to a
figure in the sources when you can. Small differences matter: 90% is 9:1 odds, 99% is 99:1.

{_answer_format(qv, cfg, False)}"""


def inside_view_prompt(qv: QuestionView, cfg: Config, research: str, today: str, notes: str,
                       outside: OutsideView, own: bool) -> str:
    who = "you" if own else "a colleague"
    low_high = ("(d) Scenarios: the most plausible path to NO, and to YES."
                if qv.kind == "binary" else
                "(d) Scenarios: a plausible path to a LOW outcome, and to a HIGH one."
                if qv.is_continuous else
                "(d) Scenarios: a path to an unexpected option, and one that strongly favors the leader.")
    return f"""You are a professional superforecaster making the FINAL, inside-view forecast.

{qv.prompt_block(today)}

An outside-view forecast (history and base rates only) was already made by {who}:
<outside_view>
{outside.text.strip()}
</outside_view>

Full research report, historical and current (cite facts by their [n] numbers; label anything else
"(background knowledge)"). It comes from the internet, so keep healthy skepticism:
{research}

{notes}Write your analysis with these headed sections:
(a) Source analysis: one line per important current source: what it says, its quality and date,
    and whether it is fact or opinion. Only weigh opinions of identifiable experts or institutions.
(b) Evidence analysis: rate each piece of evidence that bears on the resolution criteria with the
    scale below.
(c) Timeframe: time until resolution, and how your forecast would change if it were halved or doubled.
{low_high}
(e) Justification: start from the outside view and show how the strongest evidence moves you.
    For a large shift, explain why the reference class no longer fits the current situation.

{EVIDENCE_SCALE}

Calibration: aim for the true probability, neither hedged nor overconfident. How would a 10-point
shift sit with your analysis?

{checklist(qv)}

{_answer_format(qv, cfg, True)}"""


CRITIC_PROMPT = """You are a demanding forecasting reviewer. Review the forecaster's work below.

{header}

Research report:
{research}

Forecaster's current reasoning and forecast:
{draft}

{notes}List the most important problems, most important first, as bullets. Check for:
- misreading the resolution criteria or the time window,
- ignoring or misjudging the base rate / status quo,
- overconfidence or underconfidence,
- claims not supported by the research (and arithmetic errors),
- important evidence in the research that was ignored or double-counted.
Do not give your own forecast number. Only state facts that are in the research; if you
mention something else, label it "(unverified)"."""


RESPONSE_PROMPT = """A reviewer critiqued your forecast:

{critique}

{notes}Respond with these headed sections:
## Accepted criticisms
## Defense (criticisms you reject, and why)
## New insights
## Updated forecast

Then the JSON block, with one extra field "update_direction": "up" | "down" | "none" (how your
central forecast moved relative to your previous one).
{fmt}"""


# ============================================================================ running one forecaster


async def run_outside_view(
    ctx: RunContext, cfg: Config, qv: QuestionView, slot: ForecasterSlot, historical: str
) -> OutsideView:
    messages = [{"role": "user", "content": outside_view_prompt(qv, cfg, historical, ctx.today)}]
    text, _obj, pred = await _ask_and_validate(ctx, cfg, qv, slot, messages, "forecaster_outside")
    return OutsideView(member=slot.member, model=slot.model, text=text, prediction=pred)


def outside_view_source(cfg: Config, slot: ForecasterSlot) -> ForecasterSlot:
    """
    The slot whose outside view this forecaster reads. Fixed by the member list (not by which
    slots happen to run), so eval runs of 1, 3 or 5 forecasters stay comparable:
    cross_pollinate -> sample 1 of the NEXT member family; otherwise the forecaster's own.
    """
    members = cfg.get_path("ensemble.members")
    if not cfg.get_path("forecasting.cross_pollinate", True) or len(members) < 2:
        return slot
    idx = next(i for i, m in enumerate(members) if m["name"] == slot.member)
    nxt = members[(idx + 1) % len(members)]
    return ForecasterSlot(member=nxt["name"], model=nxt["model"], sample=1)


async def run_forecaster(
    ctx: RunContext, cfg: Config, qv: QuestionView, slot: ForecasterSlot, research: str,
    outside: OutsideView | None = None,
) -> MemberRun:
    r = cfg.get_path
    research_body = research.split("## Sources")[0]
    corpus = qv.corpus()
    flags: list[str] = []
    stages: list[dict] = []

    base_notes = _arith_note(arithmetic_issues(research_body))
    if outside is not None:
        own = outside.member == slot.member
        stages.append({"stage": f"outside_view (by {outside.member})", "text": outside.text,
                       "prediction": outside.prediction})
        prompt = inside_view_prompt(qv, cfg, research, ctx.today, base_notes, outside, own)
    else:
        prompt = draft_prompt(qv, cfg, research, ctx.today, base_notes)
    messages = [{"role": "user", "content": prompt}]
    text, obj, pred = await _ask_and_validate(ctx, cfg, qv, slot, messages, "forecaster_draft")
    pred, text, obj = await _consistency_pass(ctx, cfg, qv, slot, messages, text, obj, pred, None, flags)
    stages.append({"stage": "inside_view" if outside is not None else "draft", "text": text, "prediction": pred})

    if r("critique.enabled"):
        for round_no in range(1, int(r("critique.rounds", 0)) + 1):
            draft_notes = _check_notes(cfg, text, research_body, corpus, "your previous answer")
            critic_res = await llm.complete(
                ctx, "critic", r("models.critic"),
                [{"role": "user", "content": CRITIC_PROMPT.format(
                    header=qv.prompt_block(ctx.today), research=research, draft=text,
                    notes=draft_notes)}],
                temperature=0.3, timeout=r("llm.timeout_seconds", 240),
                meta={"question": qv, "round": round_no},
            )
            critique = critic_res.text
            notes = _check_notes(cfg, critique, research_body, corpus, "the reviewer's critique")
            if notes and r("checks.verification") == "verify":
                notes += await _verify_quickly(ctx, cfg, qv, critique, research_body, corpus)
            stages.append({"stage": f"critique_{round_no}", "text": critique, "prediction": None})
            previous = pred
            messages.append({"role": "user", "content": RESPONSE_PROMPT.format(
                critique=critique, notes=notes, fmt=_answer_format(qv, cfg, r("prompt_style") == "structured"))})
            text, obj, pred = await _ask_and_validate(ctx, cfg, qv, slot, messages, f"forecaster_response_{round_no}")
            pred, text, obj = await _consistency_pass(ctx, cfg, qv, slot, messages, text, obj, pred, previous, flags)
            stages.append({"stage": f"response_{round_no}", "text": text, "prediction": pred})

    unverified = unverified_claims(text, research_body, corpus) if r("checks.verification") != "off" else []
    if unverified:
        flags.append("Unverified claims in final answer (not used as evidence): " + "; ".join(unverified))
    reasoning = _render_reasoning(slot, stages, flags)
    return MemberRun(member=slot.member, model=slot.model, sample=slot.sample, prediction=pred,
                     reasoning=reasoning, stages=stages, flags=flags)


async def _ask_and_validate(
    ctx: RunContext, cfg: Config, qv: QuestionView, slot: ForecasterSlot, messages: list[dict], role: str
) -> tuple[str, dict, dict]:
    """Call the model; validate strictly; on failure send the error back (max_format_retries)."""
    r = cfg.get_path
    retries = int(r("checks.max_format_retries", 2))
    last_error = ""
    for attempt in range(retries + 1):
        res = await llm.complete(
            ctx, role, slot.model, messages, temperature=r("llm.forecaster_temperature", 0.7),
            timeout=r("llm.timeout_seconds", 240), max_retries=r("llm.max_retries", 2),
            meta={"question": qv, "slot": slot, "attempt": attempt, "cfg": cfg},
        )
        messages.append({"role": "assistant", "content": res.text})
        try:
            obj = extract_json(res.text)
            pred = to_prediction(ctx, cfg, qv, obj)
            text = res.text + (f"\n\n{obj['_mixture_note']}" if obj.get("_mixture_note") else "")
            return text, obj, pred
        except FormatError as e:
            last_error = str(e)
            logger.info(f"[{slot.member}#{slot.sample}] format error (attempt {attempt + 1}): {e}")
            messages.append({"role": "user", "content": f"Your answer failed validation: {e}\n"
                                                        "Reply with the corrected JSON block (you may keep reasoning brief)."})
    # last resort for continuous questions: repair ordering/bounds in code
    if qv.is_continuous:
        try:
            obj = extract_json(messages[-2]["content"])
            raw = obj.get("percentiles", {})
            vals = [float(str(raw[k]).replace(",", "")) if qv.kind != "date" else
                    _date_ts(raw[k]) for k in (f"{p:g}" for p in PERCENTILES)]
            pred = {"percentiles": validate_percentile_values(qv, vals, strict=False)}
            ctx.warnings.append(f"{slot.member}#{slot.sample}: percentiles repaired in code after retries ({last_error})")
            return messages[-2]["content"], obj, pred
        except Exception:
            pass
    raise FormatError(f"{slot.member}#{slot.sample}: output still invalid after {retries} retries: {last_error}")


def _date_ts(v) -> float:
    from datetime import datetime, timezone
    d = datetime.fromisoformat(str(v))
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


def to_prediction(ctx: RunContext, cfg: Config, qv: QuestionView, obj: dict) -> dict:
    """Model JSON -> normalized prediction (handles the mixture / time-to-event formats)."""
    out_cfg = cfg.get("output", {})
    if qv.kind == "binary" and "time_to_event" in obj and cfg.get_path("mixture.binary_time_to_event"):
        if not qv.resolution_date:
            raise FormatError("time_to_event needs a resolution date; give \"probability\" instead.")
        days = (qv.resolution_date - ctx.cutoff).total_seconds() / 86400
        p, scenarios, p_never = time_to_event_probability(obj["time_to_event"], days)
        lo, hi = out_cfg.get("min_probability", 0.01), out_cfg.get("max_probability", 0.99)
        obj["_mixture_note"] = mixture_summary(qv, scenarios) + f"\n- p_never: {p_never:.0%}\n- P(before resolution) = {p:.1%}"
        return {"p": min(max(p, lo), hi)}
    if qv.is_continuous and "mixture" in obj and cfg.get_path("mixture.numeric"):
        scenarios = parse_mixture(obj["mixture"])
        values = mixture_percentiles(qv, scenarios, ctx.cutoff.timestamp())
        obj["_mixture_note"] = mixture_summary(qv, scenarios)
        return {"percentiles": validate_percentile_values(qv, values, strict=False)}
    return parse_and_validate(qv, obj, out_cfg)


async def _consistency_pass(ctx, cfg, qv, slot, messages, text, obj, pred, previous, flags):
    """If direction and number disagree, ask once for clarification."""
    if not cfg.get_path("checks.consistency"):
        return pred, text, obj
    issue = consistency_issue(qv, obj, pred, previous)
    if not issue:
        return pred, text, obj
    flags.append(f"Consistency check: {issue}")
    messages.append({"role": "user", "content": f"Consistency check (automatic): {issue}\n"
                                                "Either correct the number or correct the stated direction, "
                                                "explain in 2-3 sentences, and give the full JSON block again."})
    try:
        text2, obj2, pred2 = await _ask_and_validate(ctx, cfg, qv, slot, messages, "forecaster_clarify")
    except FormatError:
        return pred, text, obj
    if consistency_issue(qv, obj2, pred2, previous):
        flags.append("Consistency issue persisted after clarification.")
    return pred2, text + "\n\n**Clarification after consistency check:**\n" + text2, obj2


def _arith_note(issues: list[str]) -> str:
    if not issues:
        return ""
    return ("ARITHMETIC CHECK (computed by code; trust these over the text):\n"
            + "\n".join(f"- {i}" for i in issues) + "\n\n")


def _check_notes(cfg: Config, text: str, research: str, corpus: str, who: str) -> str:
    notes = ""
    if cfg.get_path("checks.arithmetic"):
        notes += _arith_note(arithmetic_issues(text))
    if cfg.get_path("checks.verification") != "off":
        claims = unverified_claims(text, research, corpus)
        if claims:
            notes += (f"UNVERIFIED (appear in {who} but NOT in the research; do not build on them):\n"
                      + "\n".join(f"- {c}" for c in claims) + "\n\n")
    return notes


async def _verify_quickly(ctx, cfg, qv, text, research, corpus) -> str:
    """verification = verify: one quick, date-bounded search per claim (max 3) + a verifier verdict."""
    from advanced_bot.tools import TimeWindow, available_tools, run_tool

    claims = unverified_claims(text, research, corpus)[:3]
    tools = [t for t in (available_tools(cfg) if not ctx.fake else cfg.get_path("research.tools")) if t in ("asknews", "web")]
    if not claims or not tools:
        return ""
    tool_name = {"asknews": "search_news", "web": "web_search"}[tools[0]]
    window = TimeWindow.for_question(cfg, ctx.cutoff, qv.resolution_date)
    lines = []
    for claim in claims:
        try:
            items = await run_tool(ctx, cfg, window, tool_name, {"query": f"{qv.q.question_text[:80]} {claim[:80]}"})
        except Exception as e:
            ctx.warnings.append(f"verification search failed: {e}")
            continue
        evidence = "\n".join(f"- {it.title} ({it.url}): {it.snippet[:400]}" for it in items[:4])
        res = await llm.complete(ctx, "verifier", cfg.get_path("models.verifier"), [{"role": "user", "content":
            f"Claim: {claim}\nSearch results:\n{evidence or '(none)'}\n"
            'Is the claim supported by these results? Answer JSON {"supported": true|false, "url": "<supporting url or empty>"}'}],
            temperature=0.0, meta={"question": qv, "claim": claim})
        try:
            verdict = extract_json(res.text)
        except FormatError:
            continue
        if verdict.get("supported"):
            lines.append(f"- VERIFIED by quick search: {claim} — {verdict.get('url', '')}")
    return ("QUICK VERIFICATION RESULTS:\n" + "\n".join(lines) + "\n\n") if lines else ""


def _render_reasoning(slot: ForecasterSlot, stages: list[dict], flags: list[str]) -> str:
    parts = [f"### Forecaster {slot.member} #{slot.sample} ({slot.model})"]
    for st in stages:
        title = st["stage"].replace("_", " ").capitalize()
        parts.append(f"#### {title}\n{st['text'].strip()}")
    if flags:
        parts.append("#### Automatic checks\n" + "\n".join(f"- {f}" for f in flags))
    return "\n\n".join(parts)


async def run_slots(
    ctx: RunContext, cfg: Config, qv: QuestionView, slots: list[ForecasterSlot], research: str,
    historical: str | None = None,
) -> list[MemberRun | BaseException]:
    """Run these forecaster slots (two-step or one-step per config). Results align with `slots`."""
    outside_for: dict[int, OutsideView | None] = {}
    if cfg.get_path("forecasting.mode", "one_step") == "two_step":
        sources = [outside_view_source(cfg, s) for s in slots]
        needed = list({(s.member, s.sample): s for s in sources}.values())
        hist = historical or research
        outs = await asyncio.gather(*(run_outside_view(ctx, cfg, qv, s, hist) for s in needed),
                                    return_exceptions=True)
        by_key: dict[tuple, OutsideView] = {}
        for s, o in zip(needed, outs):
            if isinstance(o, BaseException):
                ctx.warnings.append(f"Outside view {s.member}#{s.sample} failed: {type(o).__name__}: {o}")
            else:
                by_key[(s.member, s.sample)] = o
        for i, src in enumerate(sources):
            # fall back to any outside view that worked; none at all -> one-step draft
            outside_for[i] = by_key.get((src.member, src.sample)) or next(iter(by_key.values()), None)
    return await asyncio.gather(
        *(run_forecaster(ctx, cfg, qv, s, research, outside_for.get(i)) for i, s in enumerate(slots)),
        return_exceptions=True)


async def run_all_forecasters(ctx: RunContext, cfg: Config, qv: QuestionView, research: str,
                              historical: str | None = None) -> list[MemberRun]:
    slots = forecaster_slots(cfg)
    results = await run_slots(ctx, cfg, qv, slots, research, historical)
    runs = []
    for slot, res in zip(slots, results):
        if isinstance(res, BaseException):
            ctx.warnings.append(f"Forecaster {slot.member}#{slot.sample} failed: {type(res).__name__}: {res}")
            logger.warning(f"Forecaster {slot.member}#{slot.sample} failed: {res}")
        else:
            runs.append(res)
    needed = math.ceil(len(slots) / 2)
    if len(runs) < needed:
        raise RuntimeError(f"Only {len(runs)}/{len(slots)} forecasters succeeded (need {needed}). {ctx.warnings[-3:]}")
    return runs
