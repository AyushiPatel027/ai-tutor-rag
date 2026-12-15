"""Write the service's OpenAPI description to docs/openapi.json (for the ERP/Flutter team).

    python scripts/export_openapi.py            # (re)generate
    python scripts/export_openapi.py --check    # exit 1 if docs/openapi.json is out of date

tests/test_delivery.py runs the --check logic, so a route change that forgets to regenerate the
file fails the test suite.
"""
import json
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "docs" / "openapi.json"


def render() -> str:
    from app.main import app

    return json.dumps(app.openapi(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> int:
    text = render()
    if "--check" in sys.argv:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if current != text:
            print("docs/openapi.json is out of date: run `python scripts/export_openapi.py`")
            return 1
        print("docs/openapi.json is up to date")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
