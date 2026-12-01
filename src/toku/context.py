"""Context manager for project discovery and relevant code selection."""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import fnmatch
import re

from .permissions import PathPermissionError, PermissionManager


class ContextManager:
    """Manages project context and relevant code selection."""
    
    def __init__(self, project_root: Optional[Path] = None):
        self.perm = PermissionManager(project_root)
        self.project_root = self.perm.project_root
        self.ignore_patterns = self._load_ignore_patterns()
    
    def _load_ignore_patterns(self) -> List[str]:
        """Load ignore patterns from .gitignore and defaults."""
        patterns = [
            '.git', '__pycache__', '*.pyc', '.venv', 'venv', 'env',
            'node_modules', '.pytest_cache', 'dist', 'build', '*.egg-info',
            '*.log', '.DS_Store', 'Thumbs.db', '*.bak'
        ]
        
        gitignore = self.project_root / '.gitignore'
        if self.perm.is_safe_path(gitignore) and gitignore.is_file():
            try:
                with open(gitignore) as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            patterns.append(line)
            except Exception:
                pass
        
        # Add hidden files/folders
        patterns.extend(['.*'])  # All hidden files
        
        # Add common large files
        patterns.extend(['*.ipynb', '*.parquet', '*.hdf5', '*.tar.gz'])
        
        return patterns
    
    def should_ignore(self, path: Path) -> bool:
        """Check if a path should be ignored."""
        # Always ignore if outside project root (shouldn't happen)
        try:
            rel_path = path.relative_to(self.project_root)
        except ValueError:
            return True
        
        # Check if path is hidden (starts with .)
        if any(part.startswith('.') for part in rel_path.parts):
            return True
        
        # Check against patterns
        path_str = str(rel_path).replace('\\', '/')
        
        for pattern in self.ignore_patterns:
            # Skip empty patterns
            if not pattern:
                continue
            
            # Handle directory patterns (ending with /)
            if pattern.endswith('/'):
                if str(rel_path).startswith(pattern.rstrip('/')):
                    return True
                continue
            
            # Check if it's a directory name match
            if '/' not in pattern and any(part == pattern for part in rel_path.parts):
                return True
            
            # Check if any part matches the pattern
            for part in rel_path.parts:
                if fnmatch.fnmatch(part, pattern):
                    return True
        
        return not self.perm.is_safe_path(path)
    
    def discover_files(self, max_files: int = 1000) -> List[Dict[str, Any]]:
        """Discover all files in the project."""
        files = []
        for root, dirs, filenames in os.walk(self.project_root):
            root_path = Path(root)
            # Filter directories to skip ignored ones
            dirs[:] = [d for d in dirs if not self.should_ignore(root_path / d)]
            
            for filename in filenames:
                file_path = root_path / filename
                if self.should_ignore(file_path):
                    continue
                
                try:
                    rel_path = file_path.relative_to(self.project_root)
                    files.append({
                        "path": str(rel_path).replace('\\', '/'),
                        "name": filename,
                        "size": file_path.stat().st_size,
                        "is_text": self._is_likely_text(file_path),
                        "extension": file_path.suffix.lower(),
                    })
                    if len(files) >= max_files:
                        break
                except Exception:
                    continue
            
            if len(files) >= max_files:
                break
        
        return files
    
    def _is_likely_text(self, path: Path) -> bool:
        """Check if file is likely text based on extension."""
        text_extensions = {
            '.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.cpp', '.c', '.h',
            '.go', '.rs', '.rb', '.php', '.cs', '.swift', '.kt', '.scala',
            '.html', '.css', '.scss', '.json', '.xml', '.yaml', '.yml',
            '.md', '.txt', '.sh', '.bash', '.ps1', '.sql', '.r', '.m',
            '.lua', '.pl', '.pm', '.rb', '.vim', '.el', '.elc',
        }
        return path.suffix.lower() in text_extensions
    
    def load_guidance(self) -> str:
        """Load project guidance from AGENTS.md (or CLAUDE.md / CONTRIBUTING.md)."""
        for name in ('AGENTS.md', 'CLAUDE.md'):
            guidance_file = self.project_root / name
            if self.perm.is_safe_path(guidance_file) and guidance_file.is_file():
                try:
                    with guidance_file.open(encoding='utf-8') as stream:
                        return stream.read(20000)
                except (UnicodeError, OSError):
                    continue
        return ""

    def get_project_summary(self) -> Dict[str, Any]:
        """Get a summary of the project."""
        files = self.discover_files()
        file_types = {}
        total_size = 0
        
        for f in files:
            ext = f['extension'] or 'no_ext'
            file_types[ext] = file_types.get(ext, 0) + 1
            total_size += f['size']
        
        # Group by category
        categories = {
            'source': 0,
            'tests': 0,
            'docs': 0,
            'config': 0,
            'other': 0,
        }
        
        test_dirs = {'test', 'tests', '__tests__', 'spec', 'specs'}
        config_names = {
            '.gitignore', '.env.example', 'setup.py', 'setup.cfg', 'pyproject.toml',
            'package.json', 'cargo.toml', 'go.mod', 'requirements.txt', 'tox.ini',
        }

        for f in files:
            path_lower = f['path'].lower()
            name_lower = f['name'].lower()
            dirs = path_lower.split('/')[:-1]

            is_test = (
                any(d in test_dirs for d in dirs)
                or name_lower.startswith('test_')
                or name_lower.startswith('tests.')
                or name_lower.endswith('_test.py')
                or '_test.' in name_lower
                or '.test.' in name_lower
                or '.spec.' in name_lower
            )

            if is_test:
                categories['tests'] += 1
            elif name_lower in config_names:
                categories['config'] += 1
            elif f['extension'] in ['.py', '.js', '.ts', '.go', '.rs', '.java']:
                categories['source'] += 1
            elif f['extension'] in ['.md', '.txt', '.rst']:
                categories['docs'] += 1
            else:
                categories['other'] += 1
        
        return {
            "root": str(self.project_root),
            "total_files": len(files),
            "total_size_bytes": total_size,
            "file_types": file_types,
            "categories": categories,
            "has_git": (self.project_root / '.git').exists(),
            "has_readme": any((self.project_root / name).exists() for name in ['README.md', 'README.txt', 'readme.md']),
        }
    
    def find_relevant_files(self, query: str, max_files: int = 10) -> List[str]:
        """Find files relevant to a query using file paths and names."""
        files = self.discover_files()
        query_lower = query.lower()
        scored_files = []
        
        for f in files:
            if not f['is_text']:
                continue
                
            score = 0
            path_lower = f['path'].lower()
            
            # Exact match in path
            if query_lower in path_lower:
                score += 10
            
            # Word boundary matches
            words = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*', query_lower)
            for word in words:
                if len(word) > 1 and word in path_lower:
                    score += 5
                if word in f['name'].lower():
                    score += 8
            
            # Check if word appears in filename
            for word in words:
                if len(word) > 2:
                    name_lower = f['name'].lower()
                    if word in name_lower:
                        score += 6
                    # Check if part of filename matches
                    parts = name_lower.replace('.', '_').split('_')
                    for part in parts:
                        if word in part:
                            score += 4
            
            if score > 0:
                scored_files.append((score, f['path']))
        
        # Sort by score (descending), then by path
        scored_files.sort(key=lambda x: (-x[0], x[1]))
        
        # Return top matching files
        return [path for score, path in scored_files[:max_files]]
    
    def find_symbols(self, query: str, path: Optional[str] = None, max_results: int = 50) -> List[Dict[str, Any]]:
        """Find function/class/method definitions matching a query."""
        target = self.perm.validate_path(path or '.')
        results = []
        
        if not target.exists():
            return results
        
        # Definition patterns per language. Every pattern names its identifier
        # group `name` so the symbol is never taken from the wrong group.
        patterns = [
            # Python
            (r'^\s*def\s+(?P<name>\w+)\s*\(', 'function'),
            (r'^\s*class\s+(?P<name>\w+)', 'class'),
            (r'^\s*@(?P<name>\w+)', 'decorator'),
            # JavaScript/TypeScript
            (r'(?:function|const|let|var)\s+(?P<name>\w+)\s*=\s*(?:function|\(|\{)', 'function'),
            (r'(?:class|interface)\s+(?P<name>\w+)', 'class'),
            (r'(?P<name>\w+)\s*=\s*(?:\([^)]*\)|\w+)\s*=>', 'arrow_function'),
            # Rust
            (r'fn\s+(?P<name>\w+)', 'function'),
            (r'struct\s+(?P<name>\w+)', 'struct'),
            (r'trait\s+(?P<name>\w+)', 'trait'),
            (r'impl\s+(?P<name>\w+)', 'impl'),
            # Go
            (r'^func\s+(?:\([^)]*\)\s*)?(?P<name>\w+)\s*\(', 'function'),
            (r'^\s*type\s+(?P<name>\w+)', 'type'),
            # Java/C# - require an access modifier so calls are not mistaken for definitions
            (r'\b(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?[\w<>\[\]]+\s+(?P<name>\w+)\s*\(', 'method'),
            # Generic
            (r'^\s*#\s*define\s+(?P<name>\w+)', 'macro'),
        ]
        
        if target.is_file():
            files_to_search = [target]
        else:
            files_to_search = []
            for root, dirs, files in os.walk(target):
                dirs[:] = [d for d in dirs if not self.should_ignore(Path(root) / d)]
                for file in files:
                    file_path = Path(root) / file
                    if self.should_ignore(file_path):
                        continue
                    if self._is_likely_text(file_path):
                        files_to_search.append(file_path)
                        if len(files_to_search) >= 500:
                            break
                if len(files_to_search) >= 500:
                    break
        
        query_lower = query.lower()
        
        for file_path in files_to_search:
            if len(results) >= max_results:
                break
            
            try:
                resolved = self.perm.validate_path(file_path)
                if resolved.stat().st_size > 500 * 1024:  # Skip large files
                    continue
                
                with resolved.open(encoding='utf-8') as f:
                    lines = f.readlines()
                
                for line_num, line in enumerate(lines, 1):
                    line_lower = line.lower()
                    
                    # Skip if line doesn't contain query terms
                    if query_lower not in line_lower and not any(
                        word in line_lower for word in query_lower.split() if len(word) > 1
                    ):
                        continue
                    
                    for pattern, symbol_type in patterns:
                        match = re.search(pattern, line)
                        if match:
                            symbol_name = match.group('name')

                            # Check if query matches symbol name
                            if query_lower in symbol_name.lower():
                                results.append({
                                    "file": str(file_path.relative_to(self.project_root)).replace('\\', '/'),
                                    "line": line_num,
                                    "symbol": symbol_name,
                                    "type": symbol_type,
                                    "content": line.strip(),
                                })
                                break
                    
                    if len(results) >= max_results:
                        break
            except (UnicodeError, OSError, PathPermissionError):
                continue
        
        # Sort by file path and line number
        results.sort(key=lambda x: (x['file'], x['line']))
        return results[:max_results]
    
    def get_context_window(self, files: List[str], max_chars: int = 50000) -> str:
        """Get content from specific files, respecting max_chars limit."""
        context_parts = []
        total_chars = 0
        
        for file_path in files:
            if total_chars >= max_chars:
                break
            
            full_path = self.perm.validate_path(file_path)
            remaining = max_chars - total_chars
            
            try:
                rel_path = full_path.relative_to(self.project_root).as_posix()
                header = f"\n<FILE>\npath: {rel_path}\n</FILE>\n\n"
                available = max(0, remaining - len(header) - 1)
                with open(full_path, 'r', encoding='utf-8') as f:
                    content = f.read(available + 1)
                if len(content) > available:
                    marker = "\n... (truncated)"
                    content = (content[:max(0, available - len(marker))] + marker)[:available]
                part = f"{header}{content}\n"
            except FileNotFoundError:
                part = f"\n# File not found: {file_path}\n"
            except UnicodeError:
                part = f"\n# Binary or non-UTF8 file: {file_path}\n"
            except OSError:
                part = f"\n# Error reading: {file_path}\n"
            context_parts.append(part[:remaining])
            total_chars += len(context_parts[-1])
        
        return ''.join(context_parts)
