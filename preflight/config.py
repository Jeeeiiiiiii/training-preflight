"""The training configuration: one definition that both the check and the training code use.

The bug this prevents: a settings check rejects unknown fields but not missing ones, and the training
code later reads the missing field from a dictionary and crashes, after the GPUs were reserved. Here
the training code never sees the dictionary. It gets a `Config`, which can't exist with a field missing.
"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Positive = Annotated[int, Field(ge=1)]


class Section(BaseModel):
    # strict: "64" is not 64, and true is not 1. forbid: a misspelt field is an error, not ignored.
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


# Rules about more than one field: field -> what is wrong. They also run on a section with other mistakes in
# it, so that all problems show at once; that's why they accept missing and wrongly typed values.
def data_rules(d: dict) -> dict[str, str]:
    out = {}
    if d.get("prompt_source") == "fixed" and not str(d.get("instruction", "")).strip():
        out["instruction"] = "required when prompt_source is 'fixed'"
    if str(d.get("units", "")).strip().upper().startswith("REPLACE"):
        out["units"] = "still has the template's placeholder text"
    return out


def training_rules(t: dict) -> dict[str, str]:
    out = {}
    whole = {k: v for k, v in t.items() if type(v) is int and v >= 0}
    if "steps" in whole and whole["steps"] and whole.get("warmup_steps", 0) >= whole["steps"]:
        out["warmup_steps"] = "must be smaller than steps, or training never reaches full speed"
    if "batch_size" in whole and whole.get("gpus") and whole["batch_size"] % whole["gpus"]:
        out["batch_size"] = f"{whole['batch_size']} can't be split evenly over {whole['gpus']} GPUs"
    return out


def _raise(section, rules):
    found = rules(section.model_dump())
    if found:
        raise ValueError("; ".join(f"{k}: {v}" for k, v in found.items()))
    return section


class Data(Section):
    dataset: Text
    prompt_source: Literal["task", "fixed"]
    instruction: str = ""          # only `fixed` uses it; see the rule below
    units: Text                    # what the numbers mean; nobody can guess this later

    @model_validator(mode="after")
    def rules(self):
        return _raise(self, data_rules)


class Training(Section):
    steps: Positive
    batch_size: Positive
    learning_rate: Annotated[float, Field(gt=0)]
    warmup_steps: Annotated[int, Field(ge=0)] = 0
    gpus: Positive
    seed: int = 42

    @model_validator(mode="after")
    def rules(self):
        return _raise(self, training_rules)


class Config(Section):
    name: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]
    data: Data
    training: Training


class ConfigError(Exception):
    """Every problem in the file, each starting with the exact field."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def parse(raw: dict) -> Config:
    try:
        return Config.model_validate(raw)
    except ValidationError as e:
        problems = {}
        for err in e.errors():
            where = ".".join(map(str, err["loc"]))
            if err["type"] == "value_error":
                continue                           # our own rules: added below, whatever else is wrong
            if err["type"] == "missing":
                problems[where] = "missing"
            elif err["type"] == "extra_forbidden":
                problems[where] = "unknown field, check the spelling"
            else:
                problems[where] = f"{err['msg']}, got {err['input']!r}"
        for section, rules in (("data", data_rules), ("training", training_rules)):
            if isinstance(raw.get(section), dict):
                for field, text in rules(raw[section]).items():
                    problems.setdefault(f"{section}.{field}", text)
        raise ConfigError([f"{k}: {v}" for k, v in problems.items()]) from None


def load(path: Path) -> Config:
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as e:      # not TOML, not UTF-8, or a number or nesting too large to read
        raise ConfigError([f"(file): not valid TOML: {e}"]) from None
    except OSError as e:
        raise ConfigError([f"(file): can't be read: {e.strerror}"]) from None
    return parse(raw)
