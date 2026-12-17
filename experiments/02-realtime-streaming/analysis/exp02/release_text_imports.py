"""Static repository-local imports and the inventory symbols reachable from builder routines."""

import ast
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Import:
    path: str
    symbol: str
    binding: str
    line: int


def dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (base := dotted_name(node.value)):
        return f"{base}.{node.attr}"
    return ""


def definitions(nodes, prefix=""):
    for node in nodes:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + node.name, node
            if isinstance(node, ast.ClassDef):
                yield from definitions(node.body, prefix + node.name + ".")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    yield prefix + target.id, node


class BuilderImports:
    def __init__(self, root):
        self.root = root

    def missing_builders(self, builders):
        return {builder for builder in builders if not (self.root / builder.split(":", 1)[0]).is_file()}

    @lru_cache(maxsize=None)
    def module_path(self, parts):
        if parts:
            path = Path(*parts)
            for candidate in (path.with_suffix(".py"), path / "__init__.py"):
                if (self.root / candidate).is_file():
                    return candidate.as_posix()
        return ""

    def imports(self, path, nodes):
        folder = Path(path).parent.parts
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = tuple(alias.name.split("."))
                    target = self.module_path(parts) or self.module_path(folder + parts)
                    if target:
                        yield Import(target, "", alias.asname or alias.name, node.lineno)
            elif isinstance(node, ast.ImportFrom):
                parts = tuple(node.module.split(".")) if node.module else ()
                if node.level:
                    if node.level > len(folder) + 1:
                        continue
                    parts = folder[:len(folder) + 1 - node.level] + parts
                elif not self.module_path(parts) and not (self.root / Path(*parts)).is_dir():
                    parts = folder + parts
                target = self.module_path(parts)
                for alias in node.names:
                    submodule = self.module_path(parts + (alias.name,))
                    if submodule or target:
                        yield Import(submodule or target, "" if submodule else alias.name,
                                     alias.asname or alias.name, node.lineno)

    @lru_cache(maxsize=None)
    def module(self, path):
        tree = ast.parse((self.root / path).read_bytes(), filename=path)
        return (dict(definitions(tree.body)), tuple(self.imports(path, tree.body)),
                tuple(self.imports(path, ast.walk(tree))))

    def graph(self, builders):
        """Record all explicit local import sites, including nested imports and cycles."""
        graph = {}
        builders = set(builders)
        pending = {builder.split(":", 1)[0] for builder in builders - self.missing_builders(builders)}
        while pending:
            path = pending.pop()
            edges = self.module(path)[2]
            graph[path] = [dict(line=e.line, target=e.path, symbol=e.symbol or None)
                           for e in sorted(set(edges), key=lambda e: (e.line, e.path, e.symbol, e.binding))]
            pending.update({edge.path for edge in edges} - graph.keys())
        return dict(sorted(graph.items()))

    @lru_cache(maxsize=None)
    def references(self, builder):
        """Follow statically named references from a content routine, including imported aliases."""
        if self.missing_builders((builder,)):
            return set()
        pending = [(*builder.split(":", 1), False)]
        seen = set()
        imported = set()
        while pending:
            path, symbol, crossed_import = item = pending.pop()
            if item in seen:
                continue
            seen.add(item)
            symbols, globals_, _ = self.module(path)
            if crossed_import:
                imported.add(f"{path}:{symbol}")
            node = symbols.get(symbol)
            nodes = tuple(ast.walk(node)) if node else ()
            bindings = {edge.binding: edge for edge in (*globals_, *self.imports(path, nodes))}
            names = {name for n in nodes if isinstance(n, (ast.Name, ast.Attribute))
                     and isinstance(n.ctx, ast.Load) and (name := dotted_name(n))}
            if node is None:
                # The symbol may be re-exported from another module.
                names.add(symbol)
            for name in names:
                parts = name.split(".")
                for length in range(len(parts), 0, -1):
                    prefix = ".".join(parts[:length])
                    edge = bindings.get(prefix)
                    if edge:
                        suffix = parts[length:]
                        if edge.symbol and edge.symbol != "*":
                            suffix = [edge.symbol, *suffix]
                        if suffix:
                            pending.append((edge.path, ".".join(suffix), True))
                        break
                    if prefix in symbols:
                        pending.append((path, prefix, crossed_import))
                        break
        return imported
