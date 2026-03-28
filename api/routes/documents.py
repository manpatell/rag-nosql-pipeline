from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel

from api.dependencies import get_ingestion_pipeline, get_mongo
from rag_pipeline.database.mongo_store import MongoDocumentStore
from rag_pipeline.pipeline.ingestion import IngestionPipeline

router = APIRouter()


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    chunk_count: int
    status: str
    error: str | None
    created_at: str
    updated_at: str


class IngestionResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    elapsed_seconds: float
    status: str
    error: str | None = None


@router.post(
    "/ingest",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a document into the knowledge base",
)
async def ingest_document(
    file: UploadFile = File(...),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
):
    if file.size and file.size > 200 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds 200 MB limit",
        )

    data = await file.read()
    result = pipeline.ingest(data=data, filename=file.filename or "upload")

    return IngestionResponse(
        document_id=result.document_id,
        filename=result.filename,
        chunk_count=result.chunk_count,
        elapsed_seconds=round(result.elapsed_seconds, 3),
        status=result.status,
        error=result.error,
    )


@router.get(
    "/",
    response_model=list[DocumentResponse],
    summary="List all documents in the knowledge base",
)
def list_documents(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, le=500),
    skip: int = Query(default=0, ge=0),
    mongo: MongoDocumentStore = Depends(get_mongo),
):
    records = mongo.list_documents(status=status_filter, limit=limit, skip=skip)
    return [
        DocumentResponse(
            document_id=r.document_id,
            filename=r.filename,
            file_type=r.file_type,
            file_size_bytes=r.file_size_bytes,
            chunk_count=r.chunk_count,
            status=r.status,
            error=r.error,
            created_at=r.created_at.isoformat() if r.created_at else "",
            updated_at=r.updated_at.isoformat() if r.updated_at else "",
        )
        for r in records
    ]


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get metadata for a specific document",
)
def get_document(
    document_id: str,
    mongo: MongoDocumentStore = Depends(get_mongo),
):
    record = mongo.get_document(document_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id!r} not found",
        )
    return DocumentResponse(
        document_id=record.document_id,
        filename=record.filename,
        file_type=record.file_type,
        file_size_bytes=record.file_size_bytes,
        chunk_count=record.chunk_count,
        status=record.status,
        error=record.error,
        created_at=record.created_at.isoformat() if record.created_at else "",
        updated_at=record.updated_at.isoformat() if record.updated_at else "",
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and its vectors",
)
def delete_document(
    document_id: str,
    mongo: MongoDocumentStore = Depends(get_mongo),
):
    from api.dependencies import get_qdrant
    from rag_pipeline.config import get_settings

    settings = get_settings()
    from rag_pipeline.database.qdrant_store import QdrantVectorStore

    qdrant = QdrantVectorStore(
        host=settings.qdrant.host,
        port=settings.qdrant.port,
        collection_name=settings.qdrant.collection_name,
    )
    qdrant.delete_by_document_id(document_id)

    deleted = mongo.delete_document(document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id!r} not found",
        )
