# Training preflight

Find a wrong training setting before the GPUs are reserved, and name the exact field.

**The problem.** A settings check can reject unknown fields and still miss an absent one. The file passes, and the
training code crashes later when it reads the field that isn't there. A user reported this for an open robotics training
repository ([AIRoA-0, issue #4](https://github.com/airoa-org/AIRoA-0/issues/4)): without `data.instruction`, the settings were
accepted and building the training setup then failed with a `KeyError`. This is a separate small example of the pattern. It
contains none of their code, and I confirmed their bug by reading, not by running it.

**The fix.** The check and the training code share one typed definition ([preflight/config.py](preflight/config.py), using
Pydantic). Training receives a `Config`, never the raw file, so a field the check forgot can't be read at all.

```text
FAIL  bad.toml
      - data.instruction: required when prompt_source is 'fixed'
      - training.batch_size: 30 can't be split evenly over 8 GPUs
nothing was reserved
```

## Run it
```powershell
pip install -r requirements.txt
pytest -q
python -m preflight.train --check configs/task-prompt.toml     # check only, for CI
python -m preflight.train configs/task-prompt.toml             # check, then train a toy model
```

## Choices
- `instruction` is required only when one fixed prompt is used for every record. When prompts come from the data it may be
  left out. In a real project the owner of the training code makes that call.
- All problems are listed at once, including rules that involve two fields.
- Several files are all checked before any of them starts.
- The GPUs and the model are pretend; the point is the order: check, then reserve.
- Not checked: whether the dataset exists and has the right columns.
