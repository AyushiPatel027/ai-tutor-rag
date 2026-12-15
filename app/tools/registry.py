from app.tools.spec import ToolSpec

_TOOLS: dict[str, ToolSpec] = {}


def register(spec: ToolSpec) -> ToolSpec:
    if spec.id in _TOOLS:
        raise ValueError(f"Duplicate tool id: {spec.id}")
    _TOOLS[spec.id] = spec
    return spec


def get_tool(tool_id: str) -> ToolSpec | None:
    _load_all()
    return _TOOLS.get(tool_id)


def list_tools(role: str | None = None, portal: str | None = None) -> list[ToolSpec]:
    _load_all()
    return [
        t
        for t in _TOOLS.values()
        if (role is None or role.lower() in t.roles) and (portal is None or t.portal == portal)
    ]


def _load_all() -> None:
    # Importing a portal module registers its tools; imported lazily to avoid import cycles.
    from app.tools import (  # noqa: F401
        admin, admin_records, engines, parent, parent_records, student, student_records, teacher, teacher_records,
    )
