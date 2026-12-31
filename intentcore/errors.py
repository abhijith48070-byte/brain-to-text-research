"""Exception types. Every failure in the core is an IntentCoreError so callers can fail closed."""


class IntentCoreError(Exception):
    """Base class for all errors raised by this package."""


class ObservationError(IntentCoreError):
    """A decoder observation is malformed or uses concepts outside the vocabulary."""


class GateError(IntentCoreError):
    """The confidence gate cannot make a trustworthy decision (for example, no calibration)."""


class PlanError(IntentCoreError):
    """A plan (from a template or a language model) failed validation."""


class LLMError(IntentCoreError):
    """The language-model call failed or returned unusable output."""


class SourceError(IntentCoreError):
    """A concept source could not produce an observation."""


class ToolError(IntentCoreError):
    """A tool could not produce its artifact."""
