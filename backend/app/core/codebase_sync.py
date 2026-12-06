import os
import time
import json
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
from datetime import datetime

from app.core.code_parser import CodeParser, LANGUAGE_EXTENSIONS
from app.core.vector_store import VectorStore
from app.core.embeddings import EmbeddingGenerator

logger = logging.getLogger(__name__)

DEFAULT_IGNORED_DIRS = {
    ".git", ".github", "node_modules", "venv", ".venv", "env", ".env",
    "__pycache__", "dist", "build", ".idea", ".vscode", "Data",
    ".gemini", ".mypy_cache", ".pytest_cache", ".next", ".turbo",
    "coverage", "target", "bin", "obj"
}

DEFAULT_IGNORED_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Pipfile.lock", ".DS_Store", "thumbs.db"
}


class CodebaseSynchronizer:
    """
    Scans a local codebase, detects file modifications, uses CodeParser to extract
    AST code chunks, vectorizes them, and synchronizes state into ChromaDB.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_generator: EmbeddingGenerator,
        code_parser: Optional[CodeParser] = None,
        manifest_path: Optional[str] = None
    ):
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.code_parser = code_parser or CodeParser()
        self.manifest_path = Path(manifest_path) if manifest_path else Path("./Data/sid_manifest.json")
        self.manifest: Dict[str, Dict[str, Any]] = self._load_manifest()

    def _load_manifest(self) -> Dict[str, Dict[str, Any]]:
        """Loads sync manifest containing file paths and their last-seen hashes."""
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load manifest from {self.manifest_path}: {e}")
        return {}

    def _save_manifest(self):
        """Saves current sync manifest."""
        try:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.manifest_path, "w", encoding="utf-8") as f:
                json.dump(self.manifest, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save manifest to {self.manifest_path}: {e}")

    def _compute_file_hash(self, file_path: Path) -> str:
        """Calculates SHA256 of file content."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _load_gitignore_patterns(self, root_path: Path) -> Set[str]:
        """Reads .gitignore patterns if present."""
        gitignore = root_path / ".gitignore"
        patterns = set()
        if gitignore.is_file():
            try:
                for line in gitignore.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#"):
                        patterns.add(line.rstrip("/"))
            except Exception:
                pass
        return patterns

    def should_index_file(self, file_path: Path, root_path: Path, gitignore_patterns: Set[str]) -> bool:
        """Determines if a file should be indexed."""
        # Check ignored file names
        if file_path.name in DEFAULT_IGNORED_FILES:
            return False

        # Check file extension
        ext = file_path.suffix.lower()
        if ext not in LANGUAGE_EXTENSIONS:
            return False

        # Check ignored path parts
        parts = set(file_path.relative_to(root_path).parts)
        if any(ignored in parts for ignored in DEFAULT_IGNORED_DIRS):
            return False

        # Simple gitignore matching
        for pattern in gitignore_patterns:
            if pattern in parts or pattern == file_path.name:
                return False

        return True

    def scan_codebase(self, root_dir: str) -> List[Path]:
        """Scans directory and returns all valid source code files."""
        root = Path(root_dir).resolve()
        gitignore_patterns = self._load_gitignore_patterns(root)
        files_to_index: List[Path] = []

        for dirpath, dirnames, filenames in os.walk(root):
            # Prune ignored directories in-place
            dirnames[:] = [d for d in dirnames if d not in DEFAULT_IGNORED_DIRS and d not in gitignore_patterns]

            for fname in filenames:
                fpath = Path(dirpath) / fname
                if self.should_index_file(fpath, root, gitignore_patterns):
                    files_to_index.append(fpath)

        return files_to_index

    def sync(
        self,
        codebase_path: str,
        force_reindex: bool = False
    ) -> Dict[str, Any]:
        """
        Synchronizes codebase state with ChromaDB:
        - Detects added, modified, deleted files.
        - Parses modified/new files into AST chunks.
        - Embeds and stores chunks in ChromaDB.
        - Prunes deleted files from ChromaDB.
        """
        start_time = time.time()
        root = Path(codebase_path).resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError(f"Codebase path does not exist or is not a directory: {codebase_path}")

        logger.info(f"Starting synchronization for: {root}")
        found_files = self.scan_codebase(str(root))

        scanned_count = len(found_files)
        files_indexed = 0
        files_skipped = 0
        chunks_created = 0
        languages: Set[str] = set()

        current_rel_paths: Set[str] = set()

        for file_path in found_files:
            rel_path = str(file_path.relative_to(root)).replace("\\", "/")
            current_rel_paths.add(rel_path)
            file_hash = self._compute_file_hash(file_path)

            cached = self.manifest.get(rel_path)
            if not force_reindex and cached and cached.get("hash") == file_hash:
                files_skipped += 1
                continue

            logger.info(f"Indexing code file: {rel_path}")

            # 1. Parse into AST / code chunks
            chunks = self.code_parser.parse_file(str(file_path), repo_root=str(root))
            if not chunks:
                self.manifest[rel_path] = {"hash": file_hash, "chunks": 0, "last_synced": datetime.now().isoformat()}
                continue

            # 2. Purge previous vectors for this file if reindexing/modified
            self.vector_store.delete_by_source(rel_path)

            # 3. Generate embeddings
            texts = [c["text"] for c in chunks]
            embeddings = self.embedding_generator.generate_embeddings_batch(texts, show_progress=False)

            valid_chunks = []
            valid_embeddings = []
            for chunk, emb in zip(chunks, embeddings):
                if emb is not None:
                    valid_chunks.append(chunk)
                    valid_embeddings.append(emb)
                    languages.add(chunk.get("language", "text"))

            # 4. Insert into ChromaDB
            if valid_chunks:
                self.vector_store.add_documents(valid_chunks, valid_embeddings)
                chunks_created += len(valid_chunks)

            # Update manifest
            self.manifest[rel_path] = {
                "hash": file_hash,
                "chunks": len(valid_chunks),
                "last_synced": datetime.now().isoformat()
            }
            files_indexed += 1

        # 5. Check for deleted files that are still in manifest
        files_deleted = 0
        deleted_paths = [p for p in list(self.manifest.keys()) if p not in current_rel_paths]
        for del_path in deleted_paths:
            logger.info(f"Removing deleted file from index: {del_path}")
            self.vector_store.delete_by_source(del_path)
            del self.manifest[del_path]
            files_deleted += 1

        self._save_manifest()
        duration = round(time.time() - start_time, 2)

        summary = {
            "success": True,
            "message": f"Codebase synchronized in {duration}s",
            "files_scanned": scanned_count,
            "files_indexed": files_indexed,
            "files_skipped": files_skipped,
            "files_deleted": files_deleted,
            "chunks_created": chunks_created,
            "languages": sorted(list(languages)),
            "duration_seconds": duration
        }
        logger.info(f"Sync complete: {summary}")
        return summary
