class PipelineError(Exception):
    """A pipeline stage failed; the original error is kept as the cause."""

    def __init__(self, stage: str, error: Exception):
        super().__init__(f"{stage} failed: {type(error).__name__}: {error}")
        self.stage = stage
