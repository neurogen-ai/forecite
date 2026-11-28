"""Per-experiment config files: the source of truth for instance values.

One ``<stem>.py`` here per experiment module in ``neurogen/experiments/``. A
config file holds that experiment's ``_UPPER_SNAKE`` constants and its
constructed config objects (model config, optimizer and scheduler specs,
window dates); the experiment module imports them with a plain
``from neurogen.config.experiment_configs.<stem> import ...`` and nothing else.

These files are gitignored (``__init__.py`` excepted): experiment files stay
in history, the specific configs do not. A checkout needs its config files
present to load experiments. See ``plans/releases/v2.5.0.md`` (ratified
section at the end) for the contract.
"""
