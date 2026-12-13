"""Allow ``python -m clinical_bayes_trial_cli``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
