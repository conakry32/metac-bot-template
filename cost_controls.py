"""
Budget guard and LLM cost reporting for the bot.

- `check_openrouter_budget()` reads the OpenRouter key's lifetime usage before a
  run and tells main.py to skip forecasting once it reaches the budget limit.
- `log_and_summarize_costs()` logs the LLM cost of each question and of the
  whole run, and appends the run total to the GitHub Actions job summary.

Costs come from forecasting-tools' MonetaryCostManager, which sums the cost
that OpenRouter reports for every LLM call (litellm reads `usage.cost` from
each OpenRouter response).
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Sequence

import requests

logger = logging.getLogger(__name__)

OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"

# Stop forecasting once the OpenRouter key has spent this many USD in total.
# The season budget is $100; stopping at $80 leaves headroom for calls that are
# already running and for cost the OpenRouter usage counter has not caught up on.
# Override with the OPENROUTER_BUDGET_LIMIT_USD env var (or the GitHub Actions
# repository variable of the same name).
DEFAULT_BUDGET_LIMIT_USD = 80.0
BUDGET_LIMIT_ENV_VAR = "OPENROUTER_BUDGET_LIMIT_USD"


@dataclass
class BudgetStatus:
    usage_usd: float
    limit_usd: float

    @property
    def remaining_usd(self) -> float:
        return self.limit_usd - self.usage_usd

    @property
    def over_budget(self) -> bool:
        return self.usage_usd >= self.limit_usd


class BudgetCheckError(RuntimeError):
    """The OpenRouter usage could not be read, so the budget cannot be enforced."""


def get_budget_limit_usd() -> float:
    raw = os.getenv(BUDGET_LIMIT_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_BUDGET_LIMIT_USD
    try:
        limit = float(raw)
    except ValueError as e:
        raise BudgetCheckError(
            f"{BUDGET_LIMIT_ENV_VAR}={raw!r} is not a number of US dollars"
        ) from e
    if limit <= 0:
        raise BudgetCheckError(f"{BUDGET_LIMIT_ENV_VAR} must be above 0, got {limit}")
    return limit


def get_openrouter_usage_usd(timeout: float = 20) -> float:
    """Total USD the OpenRouter key has spent (GET /api/v1/key -> data.usage)."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise BudgetCheckError(
            "OPENROUTER_API_KEY is not set, so the OpenRouter budget cannot be checked"
        )
    try:
        response = requests.get(
            OPENROUTER_KEY_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
    except requests.RequestException as e:
        raise BudgetCheckError(f"Could not reach {OPENROUTER_KEY_URL}: {e}") from e
    if response.status_code != 200:
        # Do not echo the body: keep anything key-related out of the logs.
        raise BudgetCheckError(
            f"{OPENROUTER_KEY_URL} returned HTTP {response.status_code}"
        )
    try:
        usage = response.json()["data"]["usage"]
        return float(usage)
    except (ValueError, KeyError, TypeError) as e:
        raise BudgetCheckError(
            f"Unexpected response from {OPENROUTER_KEY_URL}: no numeric data.usage"
        ) from e


def check_openrouter_budget() -> BudgetStatus:
    """Raises BudgetCheckError if the usage cannot be read (fail closed)."""
    limit = get_budget_limit_usd()
    usage = get_openrouter_usage_usd()
    return BudgetStatus(usage_usd=usage, limit_usd=limit)


def write_job_summary(markdown: str) -> None:
    """Append to the GitHub Actions job summary. No-op outside Actions."""
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    try:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(markdown.rstrip() + "\n\n")
    except OSError as e:
        logger.warning(f"Could not write the GitHub job summary: {e}")


def log_and_summarize_costs(
    forecast_reports: Sequence[Any],
    run_total_usd: float,
    run_mode: str,
    budget: BudgetStatus,
) -> None:
    """Log each question's LLM cost and the run total; add them to the job summary."""
    from forecasting_tools import ForecastReport

    valid = [r for r in forecast_reports if isinstance(r, ForecastReport)]
    failed = [r for r in forecast_reports if not isinstance(r, ForecastReport)]

    for report in valid:
        cost = report.price_estimate or 0.0
        logger.info(f"LLM cost for {report.question.page_url}: ${cost:.4f}")

    per_question = run_total_usd / len(valid) if valid else 0.0
    logger.info(
        f"LLM cost for this run: ${run_total_usd:.4f} over {len(valid)} forecast "
        f"question(s) ({len(failed)} failed), ${per_question:.4f} per forecast question. "
        f"OpenRouter usage before the run: ${budget.usage_usd:.2f} of the "
        f"${budget.limit_usd:.2f} limit."
    )

    lines = [
        "## LLM cost",
        "",
        f"- Mode: `{run_mode}`",
        f"- Run total: **${run_total_usd:.4f}**",
        f"- Questions forecast: {len(valid)} (failed: {len(failed)})",
        f"- Average per forecast question: ${per_question:.4f}",
        f"- OpenRouter key usage before this run: ${budget.usage_usd:.2f} "
        f"(limit ${budget.limit_usd:.2f}, ${budget.remaining_usd:.2f} left)",
    ]
    if valid:
        lines += ["", "| Question | Cost (USD) |", "| --- | ---: |"]
        for report in valid:
            cost = report.price_estimate or 0.0
            lines.append(f"| {report.question.page_url} | {cost:.4f} |")
    write_job_summary("\n".join(lines))
