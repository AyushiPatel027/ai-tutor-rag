from pydantic import BaseModel


class TextIngestRequest(BaseModel):
    title: str
    standard_id: str
    subject_id: str
    medium: str
    content: str


class IngestResponse(BaseModel):
    document_id: str
    chunks_created: int


class BulkIngestFileResult(BaseModel):
    filename: str
    status: str  # "ingested" | "skipped" | "error"
    document_id: str | None = None
    chunks_created: int | None = None
    detail: str | None = None


class BulkIngestResponse(BaseModel):
    standard_id: str
    subject_id: str
    medium: str
    results: list[BulkIngestFileResult]
