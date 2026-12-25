def validate_channel_id(channel_id: int) -> None:
    if type(channel_id) is not int or channel_id == 0:
        raise ValueError("Channel ID must be a nonzero integer")
