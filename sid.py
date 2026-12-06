#!/usr/bin/env python3
"""
Sid — Local Codebase RAG & Synchronization Engine CLI
A developer-first CLI for AST-based code indexing, codebase synchronization, and contextual code querying.
"""

import sys
import os
import argparse
from pathlib import Path

# NumPy 2.x compatibility patch for ChromaDB
import numpy as np
for _alias, _target in [
    ('float_', np.float64),
    ('uint', np.uint64),
    ('int_', np.int64),
    ('complex_', np.complex128),
]:
    if not hasattr(np, _alias):
        setattr(np, _alias, _target)

# Disable ChromaDB telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"
try:
    import posthog
    posthog.capture = lambda *args, **kwargs: None
except Exception:
    pass
try:
    import chromadb.telemetry.product.posthog as chroma_posthog
    chroma_posthog.Posthog.capture = lambda *args, **kwargs: None
except Exception:
    pass

# Configure UTF-8 for Windows console
if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Add backend directory to sys.path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "backend"))

from dotenv import load_dotenv
load_dotenv(override=True)


def get_components():
    """Initializes and returns Sid core components for CLI operations."""
    try:
        from app.config import (
            GOOGLE_API_KEY, GROQ_API_KEY, CHROMA_DB_PATH, COLLECTION_NAME,
            TOP_K_RESULTS, EMBEDDING_MODEL, LLM_MODEL, MAX_CHUNK_CHARS,
            MIN_CHUNK_CHARS, MANIFEST_PATH, ensure_directories
        )
        from app.core.vector_store import VectorStore
        from app.core.embeddings import EmbeddingGenerator
        from app.core.llm_handler import LLMHandler
        from app.core.retriever import Retriever
        from app.core.code_parser import CodeParser
        from app.core.codebase_sync import CodebaseSynchronizer
    except ImportError:
        from backend.app.config import (  # type: ignore
            GOOGLE_API_KEY, GROQ_API_KEY, CHROMA_DB_PATH, COLLECTION_NAME,
            TOP_K_RESULTS, EMBEDDING_MODEL, LLM_MODEL, MAX_CHUNK_CHARS,
            MIN_CHUNK_CHARS, MANIFEST_PATH, ensure_directories
        )
        from backend.app.core.vector_store import VectorStore  # type: ignore
        from backend.app.core.embeddings import EmbeddingGenerator  # type: ignore
        from backend.app.core.llm_handler import LLMHandler  # type: ignore
        from backend.app.core.retriever import Retriever  # type: ignore
        from backend.app.core.code_parser import CodeParser  # type: ignore
        from backend.app.core.codebase_sync import CodebaseSynchronizer  # type: ignore

    ensure_directories()

    embedder = EmbeddingGenerator(api_key=GOOGLE_API_KEY, model_name=EMBEDDING_MODEL)
    store = VectorStore(db_path=CHROMA_DB_PATH, collection_name=COLLECTION_NAME, embedding_generator=embedder)
    llm = LLMHandler(api_key=GROQ_API_KEY, model_name=LLM_MODEL)
    retriever = Retriever(vector_store=store, embedding_generator=embedder, llm_handler=llm, top_k=TOP_K_RESULTS)
    parser = CodeParser(max_chunk_chars=MAX_CHUNK_CHARS, min_chunk_chars=MIN_CHUNK_CHARS)
    synchronizer = CodebaseSynchronizer(
        vector_store=store,
        embedding_generator=embedder,
        code_parser=parser,
        manifest_path=MANIFEST_PATH
    )

    return {
        "store": store,
        "synchronizer": synchronizer,
        "retriever": retriever,
        "parser": parser
    }


def cmd_sync(args):
    """Synchronize a local codebase path into Sid's vector store."""
    components = get_components()
    sync_engine = components["synchronizer"]
    target_path = args.path or "."

    print(f"\n⚡ Synchronizing codebase at '{target_path}' (AST Parsing)...")
    res = sync_engine.sync(codebase_path=target_path, force_reindex=args.force)

    print("\n✅ Synchronization Complete!")
    print(f"  • Files Scanned  : {res['files_scanned']}")
    print(f"  • Files Indexed  : {res['files_indexed']}")
    print(f"  • Files Skipped  : {res['files_skipped']} (unchanged)")
    print(f"  • Files Deleted  : {res['files_deleted']}")
    print(f"  • Chunks Created : {res['chunks_created']}")
    print(f"  • Languages      : {', '.join(res['languages']) if res['languages'] else 'None'}")
    print(f"  • Duration       : {res['duration_seconds']}s\n")


def cmd_query(args):
    """Query the indexed codebase with a question."""
    components = get_components()
    retriever = components["retriever"]

    query_text = args.question
    print(f"\n🔍 Searching codebase for: \"{query_text}\"...\n")

    res = retriever.retrieve_and_generate(
        query=query_text,
        top_k=args.top_k,
        file_filter=args.file
    )

    if not res.get("success"):
        print(f"❌ Error: {res.get('error')}")
        return

    print("=" * 60)
    print("🤖 SID'S ANSWER:")
    print("=" * 60)
    print(res.get("answer", "No answer generated."))
    print("\n" + "=" * 60)
    print(f"📚 CODE CONTEXT SOURCES ({res.get('chunks_used', 0)} chunks used):")
    print("=" * 60)

    for i, src in enumerate(res.get("sources", []), 1):
        file_path = src.get("file_path")
        name = src.get("name")
        start = src.get("start_line")
        end = src.get("end_line")
        code_type = src.get("code_type")
        lang = src.get("language")
        print(f"[{i}] {file_path}:{start}-{end} ({code_type}: {name}) [{lang}]")

    print()


def cmd_stats(args):
    """Display index statistics."""
    components = get_components()
    store = components["store"]
    stats = store.get_stats()

    print("\n📊 SID CODEBASE INDEX STATS:")
    print("=" * 40)
    print(f"  • Collection Name : {stats.get('collection_name')}")
    print(f"  • Total Chunks    : {stats.get('total_chunks')}")
    print(f"  • Total Files     : {stats.get('total_files')}")
    print(f"  • Total Symbols   : {stats.get('total_symbols')}")
    print(f"  • Languages       : {', '.join(stats.get('languages', []))}")
    print("=" * 40)

    if args.verbose and stats.get("files"):
        print("\nIndexed Files:")
        for f in stats["files"]:
            print(f"  - {f}")
    print()


def cmd_files(args):
    """List all indexed files."""
    components = get_components()
    store = components["store"]
    files = store.list_sources()

    print(f"\n📁 INDEXED CODEBASE FILES ({len(files)} total):")
    print("=" * 40)
    for f in files:
        print(f"  • {f}")
    print()


def cmd_reset(args):
    """Reset the local codebase vector database."""
    confirm = input("\n⚠️  Are you sure you want to delete all indexed codebase vectors? (yes/no): ")
    if confirm.strip().lower() == "yes":
        components = get_components()
        components["store"].reset()
        sync_engine = components["synchronizer"]
        sync_engine.manifest = {}
        sync_engine._save_manifest()
        print("✅ Sid vector database and sync manifest wiped clean.\n")
    else:
        print("❌ Reset cancelled.\n")


def cmd_serve(args):
    """Run the FastAPI backend server."""
    import uvicorn
    from app.config import BACKEND_HOST, BACKEND_PORT
    port = args.port or BACKEND_PORT
    host = args.host or BACKEND_HOST
    print(f"\n🚀 Starting Sid API Server on http://{host}:{port}...")
    uvicorn.run("app.main:app", host=host, port=port, reload=args.reload)


def main():
    parser = argparse.ArgumentParser(
        prog="sid",
        description="Sid — Local Codebase RAG & Synchronization Engine for Developers"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available Sid commands")

    # Sync
    sync_parser = subparsers.add_parser("sync", help="Index and synchronize codebase directory")
    sync_parser.add_argument("path", nargs="?", default=".", help="Root directory of codebase to sync (default: .)")
    sync_parser.add_argument("--force", action="store_true", help="Force re-indexing of all files ignoring hash cache")
    sync_parser.set_defaults(func=cmd_sync)

    # Query
    query_parser = subparsers.add_parser("query", help="Ask a question about the indexed codebase")
    query_parser.add_argument("question", help="Question about codebase architecture, functions, logic, etc.")
    query_parser.add_argument("--top-k", type=int, default=5, help="Number of code chunks to retrieve (default: 5)")
    query_parser.add_argument("--file", help="Restrict context to a specific file")
    query_parser.set_defaults(func=cmd_query)

    # Stats
    stats_parser = subparsers.add_parser("stats", help="Show codebase index statistics")
    stats_parser.add_argument("-v", "--verbose", action="store_true", help="Show detailed list of files")
    stats_parser.set_defaults(func=cmd_stats)

    # Files
    files_parser = subparsers.add_parser("files", help="List all indexed files")
    files_parser.set_defaults(func=cmd_files)

    # Reset
    reset_parser = subparsers.add_parser("reset", help="Wipe codebase vector database")
    reset_parser.set_defaults(func=cmd_reset)

    # Serve
    serve_parser = subparsers.add_parser("serve", help="Start the Sid FastAPI REST server")
    serve_parser.add_argument("--port", type=int, help="Server port")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Server host")
    serve_parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    serve_parser.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
