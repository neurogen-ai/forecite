"""Per-experiment config files: the shipped defaults for instance values.

One ``<stem>.py`` here per builtin experiment module in
``neurogen/experiments/``. A config file holds that experiment's
``_UPPER_SNAKE`` constants and its constructed config objects (model config,
optimizer and scheduler specs, window dates); the experiment module imports
them with a plain ``from neurogen.config.experiment_configs.<stem> import *``
and nothing else.

These files are tracked public defaults so a builtin experiment loads from an
installed wheel. Per-project overrides resolve from the project root
(``plans/releases/archive/0.1.md`` section 7) rather than by editing this package.
See ``plans/legacy/releases/v2.5.0.md`` (ratified section at the end) for the
original contract.
"""
