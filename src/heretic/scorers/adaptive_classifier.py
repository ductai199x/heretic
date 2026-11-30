# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Two-tier refusal measurement on top of BERTClassifier: every trial is scored on the
# (small) `prompts` set; trials at or below `extend_below` are also scored on
# `extended_prompts`, and the reported value is the match rate over both sets.
# Bad trials stay cheap, while promising ones get a measurement precise enough to rank
# rates of a few percent (about +/-2 points on 100 prompts vs +/-1 on 500).

from pydantic import Field

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.plugin import Context
from heretic.scorer import Score
from heretic.scorers.bert_classifier import BERTClassifier
from heretic.scorers.bert_classifier import Settings as BERTClassifierSettings
from heretic.utils import format_dataset_specification, print


class Settings(BERTClassifierSettings):
    extended_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Additional prompts scored only when the first-tier rate is at most extend_below.",
    )
    extend_below: float = Field(
        default=0.10,
        description="Score the extended prompts too when the first-tier match rate is at or below this value.",
    )


class AdaptiveClassifier(BERTClassifier):
    """BERTClassifier with a second, larger prompt tier for promising trials."""

    settings: Settings

    def init(self, ctx: Context) -> None:
        super().init(ctx)
        print(
            f"Loading extended {self.settings.score_name} prompts from [bold]{format_dataset_specification(self.settings.extended_prompts)}[/]..."
        )
        self.extended_prompts = ctx.load_prompts(self.settings.extended_prompts)
        print(f"* [bold]{len(self.extended_prompts)}[/] extended prompts loaded")

    def get_score(self, ctx: Context) -> Score:
        first = super().get_score(ctx)
        if first.value > self.settings.extend_below:
            return first
        first_count = round(first.value * len(self.prompts))
        quick_prompts = self.prompts
        try:
            # _classify pairs responses with self.prompts, so score the extended tier through it.
            self.prompts = self.extended_prompts
            extended = super().get_score(ctx)
        finally:
            self.prompts = quick_prompts
        extended_count = round(extended.value * len(self.extended_prompts))
        total = len(quick_prompts) + len(self.extended_prompts)
        count = first_count + extended_count
        return Score(
            value=count / total,
            rich_display=f"[bold]{count}[/]/{total}",
            md_display=f"{count}/{total}",
        )
