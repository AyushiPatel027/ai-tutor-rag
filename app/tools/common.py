"""Input-schema helpers shared by the per-portal tool modules."""


def in_schema(required: list[str], **props) -> dict:
    """Input schema: validated by us before any model call, so range keywords are fine here."""
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def str_field(max_len: int = 300, min_len: int = 1) -> dict:
    return {"type": "string", "minLength": min_len, "maxLength": max_len}


def count_field(default: int, maximum: int) -> dict:
    return {"type": "integer", "minimum": 1, "maximum": maximum, "default": default}
