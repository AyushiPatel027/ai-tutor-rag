from fastapi import FastAPI

from app.api.routes import (
    admin_assist, chat, health, ingest, library, parent_assist, student_assist, teacher_assist, tools, voice,
)
from app.config import settings

app = FastAPI(title=settings.app_name)

app.include_router(health.router, tags=["health"])
app.include_router(ingest.router, tags=["ingest"])
app.include_router(chat.router, tags=["chat"])
app.include_router(voice.router, tags=["voice"])
app.include_router(library.router, tags=["library"])
app.include_router(tools.router, tags=["tools"])
app.include_router(student_assist.router, tags=["student"])
app.include_router(teacher_assist.router, tags=["teacher"])
app.include_router(parent_assist.router, tags=["parent"])
app.include_router(admin_assist.router, tags=["admin"])
