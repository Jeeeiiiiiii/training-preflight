import copy
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from preflight import train
from preflight.config import Config, ConfigError, load, parse

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
FIXED = tomllib.loads((CONFIGS / "fixed-prompt.toml").read_text())
TASK = tomllib.loads((CONFIGS / "task-prompt.toml").read_text())


def problems(raw) -> list[str]:
    with pytest.raises(ConfigError) as e:
        parse(raw)
    return e.value.problems


def changed(raw, section, **values):
    raw = copy.deepcopy(raw)
    raw[section].update(values)
    return raw


@pytest.mark.parametrize("mode,instruction,ok", [
    ("fixed", "Close the lid.", True), ("fixed", None, False), ("fixed", "", False), ("fixed", "   ", False),
    ("task", None, True), ("task", "", True), ("task", "not used", True)])
def test_instruction_missing_empty_and_valid_in_each_mode(mode, instruction, ok):
    raw = changed(TASK, "data", prompt_source=mode)
    if instruction is not None:
        raw["data"]["instruction"] = instruction
    if ok:
        assert train.prompt_for(parse(raw), {"prompt": "p"}) == ("p" if mode == "task" else instruction)
    else:
        assert problems(raw) == ["data.instruction: required when prompt_source is 'fixed'"]


REQUIRED = [("name",), ("data",), ("training",)] + [
    (section, f) for section in ("data", "training")
    for f, info in Config.model_fields[section].annotation.model_fields.items() if info.is_required()]


@pytest.mark.parametrize("path", REQUIRED, ids=".".join)
def test_every_required_field_is_named_when_missing(path):
    raw = copy.deepcopy(FIXED)
    parent = raw
    for key in path[:-1]:
        parent = parent[key]
    del parent[path[-1]]
    assert problems(raw) == [".".join(path) + ": missing"]


@pytest.mark.parametrize("section,values,field", [
    ("training", {"steps": 0}, "training.steps"), ("training", {"steps": "400"}, "training.steps"),
    ("training", {"steps": True}, "training.steps"), ("training", {"learning_rate": float("nan")}, "training.learning_rate"),
    ("training", {"learning_rate": float("inf")}, "training.learning_rate"),
    ("training", {"warmup_steps": 900}, "training.warmup_steps"), ("training", {"learning_rate": -1.0}, "training.learning_rate"), ("training", {"batch_size": 30}, "training.batch_size"),
    ("training", {"warmup_steps": 400}, "training.warmup_steps"), ("training", {"learning_rte": 1.0}, "training.learning_rte"),
    ("data", {"prompt_source": "both"}, "data.prompt_source"), ("data", {"dataset": " "}, "data.dataset"),
    ("data", {"units": "REPLACE: units here"}, "data.units")])
def test_bad_values_name_the_field(section, values, field):
    found = problems(changed(FIXED, section, **values))
    assert len(found) == 1 and found[0].startswith(field + ":")


def test_all_problems_are_reported_at_once():
    raw = changed(FIXED, "training", steps=0, gpus=0)
    del raw["data"]["dataset"]
    assert {p.split(":")[0] for p in problems(raw)} == {"data.dataset", "training.steps", "training.gpus"}


@pytest.mark.parametrize("section,remove,values,fields", [
    ("data", ["instruction", "dataset"], {}, {"data.dataset", "data.instruction"}),
    ("data", ["instruction"], {"units": "REPLACE"}, {"data.instruction", "data.units"}),
    ("data", ["instruction"], {"instructon": "x"}, {"data.instruction", "data.instructon"}),
    ("training", [], {"batch_size": 63, "warmup_steps": 900}, {"training.batch_size", "training.warmup_steps"}),
    ("training", [], {"batch_size": 63, "steps": 0}, {"training.batch_size", "training.steps"})])
def test_rules_are_reported_next_to_other_mistakes(section, remove, values, fields):
    raw = changed(FIXED, section, **values)
    for f in remove:
        del raw[section][f]
    assert {p.split(":")[0] for p in problems(raw)} == fields


@pytest.mark.parametrize("name", ["", "two words", "a/b", 7])
def test_bad_names_are_refused(name):
    assert problems({**FIXED, "name": name})[0].startswith("name:")


def test_japanese_settings_work_when_output_goes_to_a_windows_file(tmp_path):
    ja = tmp_path / "ja.toml"
    text = (CONFIGS / "fixed-prompt.toml").read_text().replace("Close the lid.", "\u84cb\u3092\u9589\u3081\u3066")
    for content, code in ((text, 0), (text.replace('"fixed"', '"\u56fa\u5b9a"'), 2)):
        ja.write_text(content, encoding="utf-8")
        p = subprocess.run([sys.executable, "-m", "preflight.train", str(ja)], cwd=CONFIGS.parent, capture_output=True,
                           env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"})
        assert (p.returncode, p.stderr) == (code, b"")


def test_star_is_expanded_when_the_shell_does_not():
    assert train.main(["--check", str(CONFIGS / "*.toml")]) == 0
    assert train.main(["--check", str(CONFIGS / "*.nothing")]) == 2


def test_nothing_is_reserved_when_any_file_is_bad(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train.Gpus, "reserved", 0)
    bad = tmp_path / "bad.toml"
    bad.write_text((CONFIGS / "fixed-prompt.toml").read_text().replace('instruction = "Close the lid."', ""))
    assert train.main([str(CONFIGS / "task-prompt.toml"), str(bad)]) == 2
    assert train.Gpus.reserved == 0
    assert "data.instruction: required" in capsys.readouterr().out


def test_good_files_train(monkeypatch, capsys):
    monkeypatch.setattr(train.Gpus, "reserved", 0)
    files = [str(p) for p in sorted(CONFIGS.glob("*.toml"))]
    assert train.main(["--check", *files]) == 0 and train.Gpus.reserved == 0
    assert train.main(files) == 0 and train.Gpus.reserved == 2
    assert train.train(load(CONFIGS / "fixed-prompt.toml")) < 0.01


def test_unreadable_and_broken_files_are_problems_not_crashes(tmp_path):
    for content, text in ((None, "can't be read"), (b"a = ", "not valid TOML"), (b"a = '\xff'", "not valid TOML"),
                          (b"a = " + b"9" * 5000, "not valid TOML"), (b"a = " + b"[" * 5000, "not valid TOML")):
        p = tmp_path / "x.toml"
        if content:
            p.write_bytes(content)
        with pytest.raises(ConfigError, match=text):
            load(p)
