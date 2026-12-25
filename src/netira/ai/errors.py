class ModelError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code
        self.model: str | None = None
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None


class TransientModelError(ModelError):
    def __init__(self, code: str, retry_after: float | None = None):
        super().__init__(code)
        self.retry_after = retry_after
