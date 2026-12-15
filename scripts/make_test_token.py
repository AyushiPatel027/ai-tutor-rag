"""Mints a local test JWT matching backend-school's payload shape, for manual /chat, /voice,
and /ingest testing without a real backend-school login. Signs with this service's own
JWT_ACCESS_SECRET (.env) -- only valid against a locally-run instance of this service.

Usage:
    python scripts/make_test_token.py --role student --school-id school-demo
    python scripts/make_test_token.py --role admin --school-id school-demo
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jwt

from app.config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", default="student", choices=["student", "teacher", "admin"])
    parser.add_argument("--school-id", default="school-demo")
    parser.add_argument("--student-id", default="student-demo-1", help="the 'sub' claim")
    args = parser.parse_args()

    payload = {
        "sub": args.student_id,
        "email": f"{args.student_id}@example.com",
        "role": args.role,
        "schoolId": args.school_id,
        "branchId": "branch-demo",
        "tokenType": "access",
    }
    token = jwt.encode(payload, settings.jwt_access_secret, algorithm=settings.jwt_algorithm)
    print(token)


if __name__ == "__main__":
    main()
