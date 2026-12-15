import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.config import settings

security = HTTPBearer()


# Who may upload curriculum material (/ingest/*). backend-school's roles (Role enum in schema.prisma, sent
# upper-case in the token and compared case-insensitively here) are SUPERADMIN, SCHOOLADMIN, ACCOUNTANT, HR,
# TEACHER, PARENT, STUDENT. "admin" is kept for local test tokens (scripts/make_test_token.py). Before this
# change only "admin" and "teacher" were accepted, so a real SCHOOLADMIN token was refused.
ADMIN_ROLES = {"admin", "schooladmin", "superadmin", "teacher"}


class CurrentUser(BaseModel):
    # Maps to backend-school's access-token payload (buildJwtPayload in
    # src/modules/auth/auth.handlers.js): {sub, email, role, schoolId, branchId}.
    # Class/subject are NOT in the token — callers must pass standard_id/subject_id
    # explicitly on chat/voice/ingest requests.
    student_id: str
    email: str | None = None
    role: str | None = None
    school_id: str | None = None
    branch_id: str | None = None

    @property
    def is_admin(self) -> bool:
        return (self.role or "").lower() in ADMIN_ROLES


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> CurrentUser:
    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.jwt_access_secret,
            algorithms=[settings.jwt_algorithm],
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token"
        ) from exc

    sub = payload.get("sub")
    if not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Token missing 'sub' claim"
        )

    # The library tenant id is reserved for shared curriculum content. No real token may carry
    # it, or its holder would get read/admin access to every school's library rows.
    if settings.library_school_id and payload.get("schoolId") == settings.library_school_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid school in token"
        )

    return CurrentUser(
        student_id=sub,
        email=payload.get("email"),
        role=payload.get("role"),
        school_id=payload.get("schoolId"),
        branch_id=payload.get("branchId"),
    )


def require_roles(*roles: str):
    """Dependency factory: allows only callers whose token role is in `roles` (case-insensitive).
    Role comes from the verified JWT only -- never from the request body."""
    allowed = {r.lower() for r in roles}

    def dependency(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
        if (user.role or "").lower() not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="Role not allowed for this action"
            )
        return user

    return dependency


def require_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if not user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Admin privileges required"
        )
    return user
