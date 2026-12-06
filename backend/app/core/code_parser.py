import ast
import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# Common languages and their extensions
LANGUAGE_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
    ".sh": "bash",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
}


class CodeParser:
    """
    Code-aware and AST-based parser that splits source code files into 
    semantically meaningful chunks (classes, functions, methods, and blocks) 
    with detailed metadata for code RAG.
    """

    def __init__(self, max_chunk_chars: int = 1500, min_chunk_chars: int = 50):
        self.max_chunk_chars = max_chunk_chars
        self.min_chunk_chars = min_chunk_chars

    def parse_file(self, file_path: str, repo_root: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Parses a code file into structured chunks.
        Uses Python AST for .py files, and language-aware boundary chunking for others.
        """
        path = Path(file_path)
        if not path.is_file():
            logger.warning(f"File not found: {file_path}")
            return []

        rel_path = str(path.relative_to(repo_root)) if repo_root else path.name
        ext = path.suffix.lower()
        language = LANGUAGE_EXTENSIONS.get(ext, "text")

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            logger.error(f"Failed to read {file_path}: {e}")
            return []

        if not content.strip():
            return []

        if ext == ".py":
            return self._parse_python_ast(content, rel_path)
        else:
            return self._parse_generic_code(content, rel_path, language)

    def _parse_python_ast(self, content: str, rel_path: str) -> List[Dict[str, Any]]:
        """
        Extracts AST nodes (Classes, Functions, Async Functions, and Module level code)
        from Python source code.
        """
        chunks: List[Dict[str, Any]] = []
        lines = content.splitlines(keepends=True)
        total_lines = len(lines)

        try:
            tree = ast.parse(content, filename=rel_path)
        except SyntaxError as e:
            logger.warning(f"SyntaxError parsing {rel_path} via AST: {e}. Falling back to line-aware chunker.")
            return self._parse_generic_code(content, rel_path, "python")

        # 1. Capture module-level docstring and imports (Module Header)
        module_doc = ast.get_docstring(tree)
        first_node_line = total_lines
        for node in tree.body:
            if hasattr(node, "lineno"):
                first_node_line = min(first_node_line, node.lineno)
                break

        header_lines = lines[: max(1, first_node_line - 1)]
        header_text = "".join(header_lines).strip()
        if header_text and len(header_text) >= self.min_chunk_chars:
            chunks.append(self._create_chunk(
                text=header_text,
                file_path=rel_path,
                language="python",
                code_type="module_header",
                name=Path(rel_path).stem,
                start_line=1,
                end_line=len(header_lines),
                docstring=module_doc or ""
            ))

        # 2. Traverse top-level AST nodes
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_chunks = self._extract_function_chunk(node, lines, rel_path)
                chunks.extend(func_chunks)

            elif isinstance(node, ast.ClassDef):
                class_chunks = self._extract_class_chunks(node, lines, rel_path)
                chunks.extend(class_chunks)

        # 3. If no top-level functions or classes were found (e.g. script/config file)
        if not chunks:
            return self._parse_generic_code(content, rel_path, "python")

        return chunks

    def _extract_function_chunk(
        self, 
        node: Any, 
        lines: List[str], 
        rel_path: str, 
        parent_class: str = ""
    ) -> List[Dict[str, Any]]:
        """Extracts function/method chunk with docstring and boundary metadata."""
        start_line = node.lineno
        end_line = getattr(node, "end_lineno", start_line)
        func_text = "".join(lines[start_line - 1: end_line]).strip()

        if len(func_text) < self.min_chunk_chars:
            return []

        docstring = ast.get_docstring(node) or ""
        code_type = "method" if parent_class else "function"
        full_name = f"{parent_class}.{node.name}" if parent_class else node.name

        # If function is excessively large, split inside while preserving signature
        if len(func_text) > self.max_chunk_chars:
            return self._split_large_block(func_text, rel_path, "python", code_type, full_name, start_line)

        return [self._create_chunk(
            text=func_text,
            file_path=rel_path,
            language="python",
            code_type=code_type,
            name=full_name,
            start_line=start_line,
            end_line=end_line,
            docstring=docstring
        )]

    def _extract_class_chunks(
        self, 
        node: ast.ClassDef, 
        lines: List[str], 
        rel_path: str
    ) -> List[Dict[str, Any]]:
        """Extracts class definition and its methods as distinct chunks."""
        chunks: List[Dict[str, Any]] = []
        class_start = node.lineno
        class_end = getattr(node, "end_lineno", class_start)
        class_doc = ast.get_docstring(node) or ""
        class_text = "".join(lines[class_start - 1: class_end]).strip()

        # If the whole class is compact, store it as a single chunk
        if len(class_text) <= self.max_chunk_chars:
            chunks.append(self._create_chunk(
                text=class_text,
                file_path=rel_path,
                language="python",
                code_type="class",
                name=node.name,
                start_line=class_start,
                end_line=class_end,
                docstring=class_doc
            ))
            return chunks

        # Otherwise, extract class signature + docstring as header chunk
        header_end = class_start
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                header_end = max(class_start, item.lineno - 1)
                break

        class_header = "".join(lines[class_start - 1: header_end]).strip()
        if class_header and len(class_header) >= self.min_chunk_chars:
            chunks.append(self._create_chunk(
                text=class_header,
                file_path=rel_path,
                language="python",
                code_type="class_definition",
                name=node.name,
                start_line=class_start,
                end_line=header_end,
                docstring=class_doc
            ))

        # Extract individual methods
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method_chunks = self._extract_function_chunk(
                    item, lines, rel_path, parent_class=node.name
                )
                chunks.extend(method_chunks)

        return chunks

    def _parse_generic_code(
        self, 
        content: str, 
        rel_path: str, 
        language: str
    ) -> List[Dict[str, Any]]:
        """
        Splits generic source files (JS, TS, Go, Rust, etc.) along structural boundaries
        (functions, indentation, logical blocks) preserving line numbers.
        """
        chunks: List[Dict[str, Any]] = []
        lines = content.splitlines(keepends=True)
        total_lines = len(lines)

        current_lines: List[str] = []
        chunk_start = 1
        current_len = 0

        for idx, line in enumerate(lines, start=1):
            current_lines.append(line)
            current_len += len(line)

            # Check for natural split boundary: empty line or end of brace/block
            is_boundary = line.strip() in ("", "}", "};", "end", ")", "]);")
            is_oversized = current_len >= self.max_chunk_chars

            if (is_boundary and current_len >= 400) or is_oversized or idx == total_lines:
                chunk_text = "".join(current_lines).strip()
                if len(chunk_text) >= self.min_chunk_chars:
                    chunks.append(self._create_chunk(
                        text=chunk_text,
                        file_path=rel_path,
                        language=language,
                        code_type="code_block",
                        name=f"{Path(rel_path).name}:L{chunk_start}-L{idx}",
                        start_line=chunk_start,
                        end_line=idx,
                        docstring=""
                    ))
                current_lines = []
                current_len = 0
                chunk_start = idx + 1

        return chunks

    def _split_large_block(
        self, 
        text: str, 
        rel_path: str, 
        language: str, 
        code_type: str, 
        name: str, 
        base_start_line: int
    ) -> List[Dict[str, Any]]:
        """Subdivides an oversized block while tracking line numbers."""
        chunks = []
        lines = text.splitlines(keepends=True)
        batch = []
        curr_len = 0
        batch_start = base_start_line

        for i, line in enumerate(lines):
            batch.append(line)
            curr_len += len(line)
            if curr_len >= self.max_chunk_chars or i == len(lines) - 1:
                batch_text = "".join(batch).strip()
                batch_end = batch_start + len(batch) - 1
                if len(batch_text) >= self.min_chunk_chars:
                    chunks.append(self._create_chunk(
                        text=batch_text,
                        file_path=rel_path,
                        language=language,
                        code_type=code_type,
                        name=f"{name} (part)",
                        start_line=batch_start,
                        end_line=batch_end,
                        docstring=""
                    ))
                batch = []
                curr_len = 0
                batch_start = batch_end + 1

        return chunks

    def _create_chunk(
        self,
        text: str,
        file_path: str,
        language: str,
        code_type: str,
        name: str,
        start_line: int,
        end_line: int,
        docstring: str = ""
    ) -> Dict[str, Any]:
        """Creates a standardized code chunk dictionary with content hash."""
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return {
            "text": text,
            "source_file": file_path,
            "file_path": file_path,
            "language": language,
            "code_type": code_type,
            "name": name,
            "start_line": int(start_line),
            "end_line": int(end_line),
            "docstring": docstring[:250] if docstring else "",
            "content_hash": content_hash,
            "chunk_size": len(text),
            "created_at": datetime.now().isoformat()
        }
