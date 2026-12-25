class StoreBusyError(RuntimeError):
    pass


class SchemaError(RuntimeError):
    pass


class StateError(RuntimeError):
    pass


class NotFoundError(LookupError):
    pass
