#!/usr/bin/env python3
"""Ingest sample documents to populate a fresh knowledge base.

Usage:
    python scripts/ingest_sample_data.py

Requires running Qdrant, MongoDB, and (optionally) the embedding model.
Set environment variables or create a .env file before running.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_pipeline.config import get_settings
from rag_pipeline.database.mongo_store import MongoDocumentStore
from rag_pipeline.database.qdrant_store import QdrantVectorStore
from rag_pipeline.embeddings.encoder import build_encoder
from rag_pipeline.pipeline.ingestion import IngestionPipeline
from rag_pipeline.utils.chunker import DocumentChunker
from rag_pipeline.utils.logger import configure_logging, get_logger

configure_logging()
log = get_logger(__name__)

SAMPLE_DOCUMENTS = [
    (
        "ml_overview.txt",
        """Machine Learning Overview

        Machine learning is a branch of artificial intelligence that enables systems to
        learn from data, identify patterns, and make decisions with minimal human
        intervention.

        Supervised Learning
        In supervised learning, models are trained on labelled datasets. The algorithm
        learns to map inputs to outputs by minimising a loss function. Common algorithms
        include logistic regression, support vector machines, gradient boosting, and
        deep neural networks.

        Unsupervised Learning
        Unsupervised methods discover hidden structure in unlabelled data. Clustering
        algorithms (k-means, DBSCAN, hierarchical) group similar data points. Dimensionality
        reduction techniques (PCA, t-SNE, UMAP) project high-dimensional data into
        lower-dimensional representations suitable for visualisation.

        Reinforcement Learning
        In reinforcement learning, an agent learns by interacting with an environment and
        receiving reward signals. Policy gradient methods and Q-learning underpin most
        modern RL systems, including large language model alignment techniques such as
        RLHF.

        Model Evaluation
        Rigorous evaluation is critical. Common metrics include accuracy, precision, recall,
        F1 score, AUC-ROC for classification, and RMSE, MAE for regression. Cross-validation
        and held-out test sets guard against overfitting.
        """,
    ),
    (
        "rag_architecture.txt",
        """Retrieval-Augmented Generation (RAG) Architecture

        RAG combines a retrieval system with a generative language model to produce
        factually grounded responses. The pipeline consists of three stages.

        Ingestion
        Documents are split into chunks, embedded into dense vectors, and stored in a
        vector database (e.g., Qdrant, Weaviate, Pinecone). Metadata is stored separately
        for filtering and audit purposes.

        Retrieval
        At query time the question is embedded using the same model. The top-k most similar
        chunks are retrieved via approximate nearest-neighbour search. Hybrid search
        combines dense retrieval with sparse keyword matching (BM25) using Reciprocal Rank
        Fusion, improving recall over dense-only approaches.

        Generation
        Retrieved chunks are injected into the prompt context. The language model generates
        a response grounded in this context, citing sources. Hallucination is reduced
        because the model is instructed to answer only from the provided passages.

        Evaluation
        RAG systems are evaluated on retrieval metrics (MRR, NDCG, context recall) and
        generation metrics (faithfulness, answer relevance, context precision) using
        frameworks such as RAGAS or DeepEval.
        """,
    ),
    (
        "nosql_databases.txt",
        """NoSQL Databases for AI Applications

        NoSQL databases are designed for scalability and flexibility, making them well suited
        to AI workloads that involve unstructured or semi-structured data at scale.

        Document Stores
        MongoDB stores data as JSON-like BSON documents. Its flexible schema accommodates
        rapidly changing data models. Atlas Search provides full-text and vector search
        capabilities. Motor is the recommended async driver for Python applications.

        Vector Databases
        Vector databases index high-dimensional embeddings for sub-millisecond similarity
        search. Qdrant supports dense vectors, sparse vectors, and payload filtering in a
        single collection. Its HNSW index delivers excellent recall-latency trade-offs and
        scales to hundreds of millions of vectors.

        Key-Value and Cache Stores
        Redis serves as a low-latency cache for expensive operations such as LLM inference
        results. Its data structures (hashes, sorted sets, streams) support rate limiting,
        session management, and real-time leaderboards.

        Time Series
        InfluxDB and TimescaleDB are optimised for metrics and observability data. Pairing
        them with Grafana enables production monitoring dashboards for AI pipelines.
        """,
    ),
]


def main() -> None:
    settings = get_settings()
    log.info("connecting to services")

    encoder = build_encoder(
        use_local=settings.llm.use_local_embeddings,
        model_name=settings.embedding.model,
        device=settings.embedding.device,
        openai_api_key=settings.llm.api_key,
    )
    chunker = DocumentChunker(
        strategy=settings.chunking.strategy,
        chunk_size=settings.chunking.size,
        chunk_overlap=settings.chunking.overlap,
    )
    qdrant = QdrantVectorStore(
        host=settings.qdrant.host,
        port=settings.qdrant.port,
        collection_name=settings.qdrant.collection_name,
    )
    mongo = MongoDocumentStore(
        uri=settings.mongo.uri,
        db_name=settings.mongo.db_name,
    )
    pipeline = IngestionPipeline(qdrant=qdrant, mongo=mongo, encoder=encoder, chunker=chunker)

    log.info("ingesting sample documents", count=len(SAMPLE_DOCUMENTS))

    for filename, content in SAMPLE_DOCUMENTS:
        result = pipeline.ingest(
            data=content.encode(),
            filename=filename,
            metadata={"source": "sample_data"},
        )
        if result.status == "completed":
            log.info(
                "ingested",
                filename=filename,
                chunks=result.chunk_count,
                elapsed_s=round(result.elapsed_seconds, 2),
            )
        else:
            log.error("failed", filename=filename, error=result.error)

    log.info("done")


if __name__ == "__main__":
    main()
