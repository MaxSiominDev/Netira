from datetime import datetime


class AuthenticationError(RuntimeError):
    pass


class CollectionError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class FloodWait(CollectionError):
    def __init__(self, method: str, retry_after_utc: datetime):
        super().__init__("FLOOD_WAIT")
        self.method = method
        self.retry_after_utc = retry_after_utc
