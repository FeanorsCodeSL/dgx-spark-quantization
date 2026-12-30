from __future__ import annotations

import argparse
import bisect
import json
import os
import posixpath
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO
from urllib.parse import unquote


CHECKER_VERSION = "1.0.0"
DEFAULT_CONFIG_PATH = "docs/knowledge-base.json"
ROUTER_LINE_LIMIT = 150
PLANS_PREFIX = "plans/"
SPECIFICATION_ROOT = "docs/specification"
ADR_ROOT = "docs/adr"
ADR_INDEX = "docs/adr/README.md"
STORIES_INDEX = "docs/specification/stories.md"
IMPLEMENTATION_MAP = "docs/specification/implementation.md"
GOVERNANCE = "docs/DOCUMENTATION_GOVERNANCE.md"
ENGINEERING_CAPABILITY = "engineering"
ENGINEERING_PAGE = f"{SPECIFICATION_ROOT}/{ENGINEERING_CAPABILITY}/README.md"
SKELETON_PATHS = (
    "AGENTS.md",
    "CLAUDE.md",
    "README.md",
    "docs/README.md",
    GOVERNANCE,
    "docs/REPO_NAVIGATION_MAP.md",
    ADR_INDEX,
    "docs/agents/issue-tracker.md",
    "docs/agents/triage-labels.md",
    "docs/agents/domain.md",
    "docs/agents/verify.md",
    "docs/specification/README.md",
    ENGINEERING_PAGE,
    IMPLEMENTATION_MAP,
    "docs/specification/references.md",
    "docs/knowledge-base.json",
    "scripts/docs/check_knowledge_base.py",
)
GLOSSARY_PATHS = ("GLOSSARY.md", "GLOSSARY-MAP.md")
GOVERNANCE_HEADINGS = ("Review triggers", "Ownership")
CAPABILITY_HEADINGS = (
    "What it owns",
    "How it behaves",
    "Where to change it",
    "Source and verification",
    "Outcomes to preserve",
    "Surface",
    "Architectural decisions",
    "Topics",
)
ENGINEERING_HEADINGS = ("What it owns", "Your change", "Conventions", "Architectural decisions")
CONTRACT_HEADINGS = ("User Stories", "Test contract")
HISTORY_PHRASES = (
    "previously",
    "no longer",
    "used to",
    "now uses",
    "now returns",
    "was renamed",
    "was moved",
    "last updated",
    "not implemented yet",
    "future work",
    "rollout",
    "before this change",
    "after this change",
)
DEFAULT_HISTORY_HOMES = ("docs/adr/**", "CHANGELOG.md", "plans/**")
LIST_KEYS = (
    "source_areas",
    "test_roots",
    "story_citation_patterns",
    "external_state",
    "history_homes",
    "excluded",
    "generated",
)
KNOWN_KEYS = frozenset(("checker_version", "user_facing", "ticket_key_pattern") + LIST_KEYS)

HISTORY_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(phrase).replace(r"\ ", r"\s+") for phrase in HISTORY_PHRASES) + r")\b",
    re.IGNORECASE,
)
DATE_PATTERN = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
STAMP_PATTERN = re.compile(r"^Last verified: \d{4}-\d{2}-\d{2}$")
ADR_NAME_PATTERN = re.compile(r"^\d{4}-[a-z0-9-]+\.md$")
STORY_HEADING_PATTERN = re.compile(r"^(\S+) — ")
FENCE_OPEN_PATTERN = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
HEADING_PATTERN = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
CLOSING_HASHES_PATTERN = re.compile(r"(?:^|[ \t]+)#+$")
BACKTICK_RUN_PATTERN = re.compile(r"`+")
CODE_SPAN_PATTERN = re.compile(r"(`+)(.+?)(?<!`)\1(?!`)")
INLINE_LINK_PATTERN = re.compile(
    r"!?\[(?P<text>(?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*"
    r"(?P<target><[^<>\n]*>|[^\s()<>]*(?:\([^\s()]*\)[^\s()<>]*)*)"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?\s*\)"
)
REFERENCE_DEFINITION_PATTERN = re.compile(r"^ {0,3}\[(?!\^)([^\]]+)\]:\s*(<[^<>\n]*>|\S+)")
REFERENCE_USAGE_PATTERN = re.compile(r"!?\[(?P<text>(?:[^\[\]]|\[[^\[\]]*\])*)\](?:\[(?P<label>[^\[\]]*)\])?")
QUOTE_PREFIX_PATTERN = re.compile(r"^ {0,3}(?:> ?)+")
TABLE_ROW_PATTERN = re.compile(r"^\s*\|")
WHITESPACE_RUN_PATTERN = re.compile(r"\s+")
HTML_ANCHOR_PATTERN = re.compile(r"<a\s[^>]*?\b(?:name|id)\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
HEADING_LINK_PATTERN = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
UNDERSCORE_EMPHASIS_PATTERN = re.compile(r"(?<!\w)(_{1,2})(?=\S)(.+?)(?<=\S)\1(?!\w)")
EXTERNAL_TARGET_PATTERN = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|//)")
TRAILING_WHITESPACE_PATTERN = re.compile(r"[ \t]+$")
TAB_INDENT_PATTERN = re.compile(r"^ *\t")


class ConfigError(Exception):
    pass


class RepositoryError(Exception):
    pass


@dataclass(frozen=True, order=True)
class Finding:
    path: str
    line: int
    rule: str
    message: str


@dataclass(frozen=True)
class Config:
    checker_version: str | None = None
    user_facing: bool = False
    source_areas: tuple[re.Pattern[str], ...] = ()
    test_roots: tuple[str, ...] = ()
    story_citation_patterns: tuple[re.Pattern[str], ...] = ()
    external_state: tuple[re.Pattern[str], ...] = ()
    history_homes: tuple[re.Pattern[str], ...] = ()
    excluded: tuple[re.Pattern[str], ...] = ()
    generated: tuple[re.Pattern[str], ...] = ()
    ticket_key_pattern: re.Pattern[str] | None = None


@dataclass(frozen=True)
class Heading:
    line: int
    level: int
    text: str


@dataclass(frozen=True)
class Document:
    path: str
    lines: tuple[str, ...]
    prose: tuple[str, ...]
    code_lines: frozenset[int]
    fences: tuple[int, ...]
    headings: tuple[Heading, ...]
    inline_targets: tuple[tuple[int, str], ...]
    reference_targets: tuple[tuple[int, str], ...]
    definition_targets: tuple[tuple[int, str], ...]
    html_anchors: frozenset[str]


@dataclass(frozen=True)
class ReferenceDefinitions:
    targets: dict[str, str]
    lines: dict[int, tuple[int, str]]


@dataclass(frozen=True)
class Link:
    line: int
    target: str
    path: str
    anchor: str | None
    outside: bool


@dataclass(frozen=True)
class Report:
    findings: tuple[Finding, ...]
    files_checked: int


@dataclass
class Repository:
    root: Path
    config: Config
    files: frozenset[str]
    paths: frozenset[str]
    active: tuple[str, ...]
    content: tuple[str, ...]
    documents: dict[str, Document] = field(default_factory=dict)
    listings: dict[Path, frozenset[str]] = field(default_factory=dict)
    anchors: dict[str, frozenset[str]] = field(default_factory=dict)

    def document(self, path: str) -> Document | None:
        if path not in self.documents:
            full_path = self.root / path
            if not self.exists(path) or not full_path.is_file():
                return None
            self.documents[path] = parse_document(path, full_path.read_text(encoding="utf-8", errors="replace"))
        return self.documents[path]

    def exists(self, path: str) -> bool:
        if path == ".":
            return True
        directory = self.root
        for part in path.split("/"):
            if part not in self.listing(directory):
                return False
            directory = directory / part
        return True

    def is_directory(self, path: str) -> bool:
        return self.exists(path) and (self.root / path).is_dir()

    def listing(self, directory: Path) -> frozenset[str]:
        if directory not in self.listings:
            try:
                self.listings[directory] = frozenset(os.listdir(directory))
            except OSError:
                self.listings[directory] = frozenset()
        return self.listings[directory]

    def links(self, path: str) -> list[Link]:
        document = self.document(path)
        if document is None:
            return []
        return resolve_links(path, document.inline_targets + document.reference_targets)

    def written_links(self, path: str) -> list[Link]:
        document = self.document(path)
        if document is None:
            return []
        return resolve_links(path, document.inline_targets + document.definition_targets)

    def is_file(self, path: str) -> bool:
        return self.exists(path) and (self.root / path).is_file()

    def anchors_of(self, path: str) -> frozenset[str]:
        if path not in self.anchors:
            document = self.document(path)
            self.anchors[path] = frozenset() if document is None else document_anchors(document)
        return self.anchors[path]

    def is_generated(self, path: str) -> bool:
        return matches_any(self.config.generated, path)


def main(argv: list[str] | None = None) -> int:
    use_utf8(sys.stdout)
    use_utf8(sys.stderr)
    arguments = parse_arguments(argv)
    try:
        root = find_repository_root(Path.cwd())
        config_path = Path(arguments.config) if arguments.config else root / DEFAULT_CONFIG_PATH
        config = load_config(config_path) if arguments.config or config_path.is_file() else default_config()
        report = check_repository(root, config)
    except (ConfigError, RepositoryError) as error:
        print(f"check_knowledge_base: {error}", file=sys.stderr)
        return 2
    if config.checker_version is not None and config.checker_version != CHECKER_VERSION:
        print(
            f"check_knowledge_base: warning: the config names checker_version {config.checker_version}; "
            f"this checker is {CHECKER_VERSION}",
            file=sys.stderr,
        )
    write_report(report, arguments.format, sys.stdout)
    return 1 if report.findings else 0


def use_utf8(stream: TextIO) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace", newline="\n")


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="check_knowledge_base.py",
        description="Check a repository's documentation against the linked knowledge base standard.",
    )
    parser.add_argument("--config", help=f"config file (default: {DEFAULT_CONFIG_PATH} under the repository root)")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--version", action="version", version=CHECKER_VERSION)
    return parser.parse_args(argv)


def write_report(report: Report, output_format: str, stream: TextIO) -> None:
    if output_format == "json":
        payload = {
            "version": CHECKER_VERSION,
            "findings": [
                {"path": item.path, "line": item.line, "rule": item.rule, "message": item.message}
                for item in report.findings
            ],
            "files_checked": report.files_checked,
        }
        stream.write(json.dumps(payload, indent=2) + "\n")
        return
    for item in report.findings:
        stream.write(f"{item.path}:{item.line}: {item.rule} {item.message}\n")
    count = len(report.findings)
    noun = "finding" if count == 1 else "findings"
    stream.write(f"{count} {noun}, {report.files_checked} Markdown files checked\n")


def find_repository_root(cwd: Path) -> Path:
    output = run_git(cwd, "rev-parse", "--show-toplevel")
    return Path(output.strip())


def run_git(cwd: Path, *arguments: str, stdin: bytes | None = None, accepted: tuple[int, ...] = (0,)) -> str:
    try:
        completed = subprocess.run(["git", *arguments], cwd=cwd, input=stdin, capture_output=True, check=False)
    except OSError as error:
        raise RepositoryError(f"cannot run git: {error}") from error
    if completed.returncode not in accepted:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RepositoryError(f"not inside a Git repository: {detail}")
    return completed.stdout.decode("utf-8", errors="replace")


def load_config(path: Path) -> Config:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ConfigError(f"cannot read config {path}: {error}") from error
    if not isinstance(raw, dict):
        raise ConfigError(f"config {path} must be a JSON object")
    unknown = sorted(set(raw) - KNOWN_KEYS)
    if unknown:
        raise ConfigError(f"config {path} has unknown keys: {', '.join(unknown)}")
    version = raw.get("checker_version")
    if not isinstance(version, str) or not version:
        raise ConfigError(f"config {path} needs checker_version as a non-empty string")
    user_facing = raw.get("user_facing", False)
    if not isinstance(user_facing, bool):
        raise ConfigError(f"config {path}: user_facing must be true or false")
    lists = {key: read_string_list(raw, key, path) for key in LIST_KEYS}
    return Config(
        checker_version=version,
        user_facing=user_facing,
        source_areas=compile_config_globs(lists["source_areas"] or (), "source_areas", path),
        test_roots=tuple(normalize_path(item) for item in lists["test_roots"] or ()),
        story_citation_patterns=tuple(
            compile_citation_pattern(item, path) for item in lists["story_citation_patterns"] or ()
        ),
        external_state=compile_config_globs(lists["external_state"] or (), "external_state", path),
        history_homes=compile_config_globs(
            DEFAULT_HISTORY_HOMES if lists["history_homes"] is None else lists["history_homes"], "history_homes", path
        ),
        excluded=compile_config_globs(lists["excluded"] or (), "excluded", path),
        generated=compile_config_globs(lists["generated"] or (), "generated", path),
        ticket_key_pattern=read_ticket_key_pattern(raw.get("ticket_key_pattern"), path),
    )


def default_config() -> Config:
    return Config(history_homes=compile_globs(DEFAULT_HISTORY_HOMES))


def read_string_list(raw: dict[str, object], key: str, path: Path) -> tuple[str, ...] | None:
    if key not in raw:
        return None
    value = raw[key]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"config {path}: {key} must be a list of strings")
    return tuple(value)


def compile_regex(pattern: str, key: str, path: Path) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as error:
        raise ConfigError(f"config {path}: {key} has an invalid regex {pattern!r}: {error}") from error


def compile_citation_pattern(pattern: str, path: Path) -> re.Pattern[str]:
    compiled = compile_regex(pattern, "story_citation_patterns", path)
    if compiled.groups < 1:
        raise ConfigError(f"config {path}: story_citation_patterns entry {pattern!r} needs a capture group")
    return compiled


def read_ticket_key_pattern(value: object, path: Path) -> re.Pattern[str] | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError(f"config {path}: ticket_key_pattern must be a regex string or null")
    return compile_regex(value, "ticket_key_pattern", path)


def compile_globs(patterns: Iterable[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(glob_to_regex(pattern) for pattern in patterns)


def compile_config_globs(patterns: Iterable[str], key: str, path: Path) -> tuple[re.Pattern[str], ...]:
    compiled: list[re.Pattern[str]] = []
    for pattern in patterns:
        try:
            compiled.append(glob_to_regex(pattern))
        except re.error as error:
            raise ConfigError(f"config {path}: {key} has an invalid glob {pattern!r}: {error}") from error
    return tuple(compiled)


def compile_valid_globs(patterns: Iterable[str]) -> tuple[re.Pattern[str], ...]:
    compiled: list[re.Pattern[str]] = []
    for pattern in patterns:
        try:
            compiled.append(glob_to_regex(pattern))
        except re.error:
            continue
    return tuple(compiled)


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    glob = normalize_path(pattern)
    parts: list[str] = []
    index = 0
    while index < len(glob):
        if glob.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
        elif glob.startswith("/**", index) and index + 3 == len(glob):
            parts.append("(?:/.*)?")
            index += 3
        elif glob.startswith("**", index):
            parts.append(".*")
            index += 2
        elif glob[index] == "*":
            parts.append("[^/]*")
            index += 1
        elif glob[index] == "?":
            parts.append("[^/]")
            index += 1
        elif glob[index] == "[" and (closing := glob.find("]", index + 2)) != -1:
            parts.append(character_class(glob[index + 1 : closing]))
            index = closing + 1
        else:
            parts.append(re.escape(glob[index]))
            index += 1
    return re.compile("".join(parts), re.DOTALL)


def character_class(body: str) -> str:
    escaped = body.replace("\\", "\\\\")
    if escaped.startswith("!"):
        return "[^" + escaped[1:] + "]"
    if escaped.startswith("^"):
        return "[\\" + escaped + "]"
    return "[" + escaped + "]"


def matches_any(globs: Iterable[re.Pattern[str]], path: str) -> bool:
    return any(glob.fullmatch(path) for glob in globs)


def normalize_path(path: str) -> str:
    normalized = path.strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.rstrip("/")
    return "" if normalized == "." else normalized


def check_repository(root: Path, config: Config | None = None) -> Report:
    repository = load_repository(root, config or default_config())
    rules = (
        check_spacing,
        check_heading_levels,
        check_links_and_anchors,
        check_reachability,
        check_routers,
        check_skeleton,
        check_capabilities,
        check_topics,
        check_source_map,
        check_decision_records,
        check_history,
        check_stamps,
        check_story_citations,
        check_contracts,
        check_generated_links,
    )
    findings = sorted({finding for rule in rules for finding in rule(repository)})
    return Report(findings=tuple(findings), files_checked=len(repository.active))


def load_repository(root: Path, config: Config) -> Repository:
    output = run_git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    entries = sorted({entry.rstrip("/") for entry in output.split("\0") if entry.rstrip("/")})
    files = frozenset(entry for entry in entries if (root / entry).is_file())
    directories = {entry for entry in entries if entry not in files and (root / entry).is_dir()}
    directories |= untracked_directories(root)
    paths = set(files) | directories
    for entry in files | directories:
        parent = posixpath.dirname(entry)
        while parent:
            paths.add(parent)
            parent = posixpath.dirname(parent)
    markdown = sorted(path for path in files if path.endswith(".md"))
    active = tuple(path for path in markdown if not matches_any(config.excluded, path))
    content = tuple(path for path in active if not path.startswith(PLANS_PREFIX))
    return Repository(root=root, config=config, files=files, paths=frozenset(paths), active=active, content=content)


def untracked_directories(root: Path) -> set[str]:
    output = run_git(root, "ls-files", "-z", "--others", "--directory", "--exclude-standard")
    level = {entry.rstrip("/") for entry in output.split("\0") if entry.endswith("/") and (root / entry).is_dir()}
    found = set(level)
    while level:
        children = sorted(
            f"{parent}/{name}" for parent in level if not (root / parent / ".git").exists() for name in subfolders(root / parent)
        )
        if not children:
            break
        listing = "\0".join(f"{child}/" for child in children).encode("utf-8")
        ignored = run_git(root, "check-ignore", "-z", "--stdin", stdin=listing, accepted=(0, 1))
        excluded = {entry.rstrip("/") for entry in ignored.split("\0") if entry}
        level = {child for child in children if child not in excluded}
        found |= level
    return found


def subfolders(directory: Path) -> list[str]:
    try:
        with os.scandir(directory) as entries:
            return [entry.name for entry in entries if entry.is_dir(follow_symlinks=False) and entry.name != ".git"]
    except OSError:
        return []


def parse_document(path: str, text: str) -> Document:
    lines = split_lines(text)
    code_lines, fences = locate_fenced_code(lines)
    prose = tuple(
        "" if number in code_lines else mask_inline_code(line) for number, line in enumerate(lines, start=1)
    )
    headings = tuple(
        heading
        for number, line in enumerate(lines, start=1)
        if number not in code_lines and (heading := parse_heading(number, line)) is not None
    )
    definitions = reference_definitions(prose)
    inline_targets, reference_targets = extract_links(prose, definitions)
    html_anchors = frozenset(match.group(1) for line in prose for match in HTML_ANCHOR_PATTERN.finditer(line))
    return Document(
        path=path,
        lines=lines,
        prose=prose,
        code_lines=code_lines,
        fences=fences,
        headings=headings,
        inline_targets=inline_targets,
        reference_targets=reference_targets,
        definition_targets=tuple((line, target) for line, target in definitions.lines.values()),
        html_anchors=html_anchors,
    )


def split_lines(text: str) -> tuple[str, ...]:
    body = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not body:
        return ()
    lines = body.split("\n")
    if lines[-1] == "":
        lines.pop()
    return tuple(lines)


def locate_fenced_code(lines: tuple[str, ...]) -> tuple[frozenset[int], tuple[int, ...]]:
    code_lines: set[int] = set()
    openings: list[int] = []
    fence: str | None = None
    fence_quoted = False
    for number, line in enumerate(lines, start=1):
        quote = QUOTE_PREFIX_PATTERN.match(line)
        unquoted = line[quote.end() :] if quote else line
        if fence is not None and fence_quoted and quote is None:
            fence = None
        if fence is None:
            match = FENCE_OPEN_PATTERN.match(unquoted)
            if match and not (match.group(1).startswith("`") and "`" in match.group(2)):
                fence = match.group(1)
                fence_quoted = quote is not None
                code_lines.add(number)
                openings.append(number)
            continue
        code_lines.add(number)
        stripped = (unquoted if fence_quoted else line).strip()
        if stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
            fence = None
    return frozenset(code_lines), tuple(openings)


def mask_inline_code(line: str) -> str:
    runs = list(BACKTICK_RUN_PATTERN.finditer(line))
    masked = list(line)
    index = 0
    while index < len(runs):
        opening = runs[index]
        closing_index = next(
            (later for later in range(index + 1, len(runs)) if len(runs[later].group()) == len(opening.group())),
            None,
        )
        if closing_index is None:
            index += 1
            continue
        for position in range(opening.start(), runs[closing_index].end()):
            masked[position] = " "
        index = closing_index + 1
    return "".join(masked)


def parse_heading(number: int, line: str) -> Heading | None:
    match = HEADING_PATTERN.match(line)
    if match is None:
        return None
    text = CLOSING_HASHES_PATTERN.sub("", match.group(2) or "").strip()
    return Heading(line=number, level=len(match.group(1)), text=text)


def reference_definitions(prose: tuple[str, ...]) -> ReferenceDefinitions:
    targets: dict[str, str] = {}
    lines: dict[int, tuple[int, str]] = {}
    for number, line in enumerate(prose, start=1):
        match = REFERENCE_DEFINITION_PATTERN.match(line)
        if match is None:
            continue
        lines[number] = (number, match.group(2))
        targets.setdefault(reference_label(match.group(1)), match.group(2))
    return ReferenceDefinitions(targets=targets, lines=lines)


def reference_label(text: str) -> str:
    return WHITESPACE_RUN_PATTERN.sub(" ", text.strip()).casefold()


def extract_links(
    prose: tuple[str, ...], definitions: ReferenceDefinitions
) -> tuple[tuple[tuple[int, str], ...], tuple[tuple[int, str], ...]]:
    inline: list[tuple[int, str]] = []
    references: list[tuple[int, str]] = []
    for first_line, text in link_blocks(prose, definitions):
        starts = [0] + [index + 1 for index, character in enumerate(text) if character == "\n"]
        inline.extend(
            (line_at_offset(first_line, starts, offset), target) for offset, target in inline_links(text, 0)
        )
        masked = INLINE_LINK_PATTERN.sub(lambda match: re.sub(r"[^\n]", " ", match.group(0)), text)
        for match in REFERENCE_USAGE_PATTERN.finditer(masked):
            label = reference_label(match.group("label") or match.group("text"))
            if not label.startswith("^") and label in definitions.targets:
                references.append((line_at_offset(first_line, starts, match.start()), definitions.targets[label]))
    return tuple(inline), tuple(references)


def line_at_offset(first_line: int, line_starts: list[int], offset: int) -> int:
    return first_line + bisect.bisect_right(line_starts, offset) - 1


def link_blocks(prose: tuple[str, ...], definitions: ReferenceDefinitions) -> list[tuple[int, str]]:
    blocks: list[tuple[int, str]] = []
    current: list[tuple[int, str]] = []

    def close() -> None:
        if current:
            blocks.append((current[0][0], "\n".join(text for _, text in current)))
            current.clear()

    for number, line in enumerate(prose, start=1):
        text = QUOTE_PREFIX_PATTERN.sub(lambda match: " " * len(match.group(0)), line, count=1)
        if not text.strip() or number in definitions.lines:
            close()
            continue
        if HEADING_PATTERN.match(line) or TABLE_ROW_PATTERN.match(text):
            close()
            blocks.append((number, text))
            continue
        current.append((number, text))
    close()
    return blocks


def inline_links(text: str, base: int) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for match in INLINE_LINK_PATTERN.finditer(text):
        found.extend(inline_links(match.group("text"), base + match.start("text")))
        found.append((base + match.start("target"), match.group("target")))
    return found


def resolve_links(document_path: str, targets: Iterable[tuple[int, str]]) -> list[Link]:
    resolved = (resolve_link(document_path, line, target) for line, target in targets)
    return [link for link in resolved if link is not None]


def resolve_link(document_path: str, line: int, target: str) -> Link | None:
    destination = target[1:-1] if target.startswith("<") and target.endswith(">") else target
    if not destination or EXTERNAL_TARGET_PATTERN.match(destination):
        return None
    location, has_anchor, anchor = destination.partition("#")
    location = unquote(location.split("?", 1)[0])
    resolved_anchor = unquote(anchor) if has_anchor and anchor else None
    if not location:
        return Link(line=line, target=target, path=document_path, anchor=resolved_anchor, outside=False)
    base = "" if location.startswith("/") else posixpath.dirname(document_path)
    path = posixpath.normpath(posixpath.join(base, location.lstrip("/")))
    outside = path == ".." or path.startswith("../")
    return Link(line=line, target=target, path=path, anchor=resolved_anchor, outside=outside)


def document_anchors(document: Document) -> frozenset[str]:
    occurrences: dict[str, int] = {}
    anchors: set[str] = set(document.html_anchors)
    for heading in document.headings:
        base = github_slug(heading_plain_text(heading.text))
        slug = base
        while slug in occurrences:
            occurrences[base] += 1
            slug = f"{base}-{occurrences[base]}"
        occurrences[slug] = 0
        anchors.add(slug)
    return frozenset(anchors)


def heading_plain_text(heading: str) -> str:
    masked = CODE_SPAN_PATTERN.sub(lambda match: "\0" * len(match.group(0)), heading)
    unlinked: list[str] = []
    position = 0
    for match in HEADING_LINK_PATTERN.finditer(masked):
        unlinked.append(heading[position : match.start()])
        unlinked.append(heading[match.start(1) : match.end(1)])
        position = match.end()
    unlinked.append(heading[position:])
    text = "".join(unlinked)
    pieces: list[str] = []
    position = 0
    for match in CODE_SPAN_PATTERN.finditer(text):
        pieces.append(plain_markup(text[position : match.start()]))
        pieces.append(match.group(2).strip())
        position = match.end()
    pieces.append(plain_markup(text[position:]))
    return "".join(pieces)


def plain_markup(text: str) -> str:
    without_links = HEADING_LINK_PATTERN.sub(r"\1", text)
    without_tags = HTML_TAG_PATTERN.sub("", without_links)
    return UNDERSCORE_EMPHASIS_PATTERN.sub(r"\2", without_tags)


def github_slug(text: str) -> str:
    kept = "".join(character for character in text.strip().lower() if is_slug_character(character))
    return kept.replace(" ", "-")


def is_slug_character(character: str) -> bool:
    if character in " -":
        return True
    category = unicodedata.category(character)
    return category[0] in "LMN" or category == "Pc"


def finding(path: str, line: int, rule: str, message: str) -> Finding:
    return Finding(path=path, line=line, rule=rule, message=message)


def check_spacing(repository: Repository) -> Iterator[Finding]:
    for path in repository.active:
        document = repository.document(path)
        if document is None:
            continue
        for number, line in enumerate(document.lines, start=1):
            if TRAILING_WHITESPACE_PATTERN.search(line):
                yield finding(path, number, "KB-SPACE", "trailing whitespace")
            if TAB_INDENT_PATTERN.match(line):
                yield finding(path, number, "KB-SPACE", "line indented with a tab")


def check_heading_levels(repository: Repository) -> Iterator[Finding]:
    for path in repository.active:
        document = repository.document(path)
        if document is None:
            continue
        previous: int | None = None
        titles = 0
        for heading in document.headings:
            if previous is None and heading.level != 1:
                yield finding(path, heading.line, "KB-HEAD", f"first heading is level {heading.level}; expected #")
            if heading.level == 1:
                if titles:
                    yield finding(path, heading.line, "KB-HEAD", "second # heading")
                titles += 1
            if previous is not None and heading.level > previous + 1:
                yield finding(
                    path, heading.line, "KB-HEAD", f"heading level rises from {previous} to {heading.level}"
                )
            previous = heading.level


def check_links_and_anchors(repository: Repository) -> Iterator[Finding]:
    for path in repository.content:
        for link in repository.written_links(path):
            if link.outside:
                yield finding(path, link.line, "KB-LINK", f"link target {link.target} leaves the repository")
            elif not repository.exists(link.path):
                yield finding(path, link.line, "KB-LINK", f"link target {link.target} does not exist")
            elif link.anchor and link.path.endswith(".md") and not repository.is_directory(link.path):
                if link.anchor not in repository.anchors_of(link.path):
                    yield finding(
                        path, link.line, "KB-ANCHOR", f"anchor #{link.anchor} matches no heading in {link.path}"
                    )


def check_reachability(repository: Repository) -> Iterator[Finding]:
    content = set(repository.content)
    if "AGENTS.md" not in content:
        return
    reached: set[str] = set()
    pending = ["AGENTS.md"]
    while pending:
        path = pending.pop()
        if path in reached:
            continue
        reached.add(path)
        if path not in content:
            continue
        for link in repository.links(path):
            if link.outside:
                continue
            target = link.path
            if repository.is_directory(target):
                target = posixpath.normpath(posixpath.join(target, "README.md"))
            if target in content:
                pending.append(target)
    for path in repository.content:
        if path not in reached and not repository.is_generated(path):
            yield finding(path, 1, "KB-REACH", "not reachable from AGENTS.md through relative links")


def check_routers(repository: Repository) -> Iterator[Finding]:
    for path in repository.content:
        if posixpath.basename(path) != "AGENTS.md":
            continue
        document = repository.document(path)
        if document is None:
            continue
        if len(document.lines) > ROUTER_LINE_LIMIT:
            yield finding(
                path,
                ROUTER_LINE_LIMIT + 1,
                "KB-ROUTER",
                f"router has {len(document.lines)} lines; the limit is {ROUTER_LINE_LIMIT}",
            )
        for line in document.fences:
            yield finding(path, line, "KB-ROUTER", "router holds a fenced code block")
    if repository.exists("CLAUDE.md") and (repository.root / "CLAUDE.md").is_file():
        text = (repository.root / "CLAUDE.md").read_text(encoding="utf-8", errors="replace")
        if "\n".join(split_lines(text)).rstrip("\n") != "@AGENTS.md":
            yield finding("CLAUDE.md", 1, "KB-ROUTER", "CLAUDE.md must contain exactly @AGENTS.md")


def check_skeleton(repository: Repository) -> Iterator[Finding]:
    required = SKELETON_PATHS + ((STORIES_INDEX,) if repository.config.user_facing else ())
    for path in required:
        if not repository.is_file(path):
            yield finding(path, 1, "KB-SKELETON", f"missing skeleton file {path}")
    if not any(repository.is_file(path) for path in GLOSSARY_PATHS):
        yield finding(GLOSSARY_PATHS[0], 1, "KB-SKELETON", "missing skeleton file GLOSSARY.md or GLOSSARY-MAP.md")
    governance = repository.document(GOVERNANCE)
    if governance is None:
        return
    present = {heading.text for heading in governance.headings if heading.level == 2}
    for heading in GOVERNANCE_HEADINGS:
        if heading not in present:
            yield finding(GOVERNANCE, 1, "KB-SKELETON", f"lacks ## {heading}")


def capability_folders(repository: Repository) -> list[str]:
    prefix = SPECIFICATION_ROOT + "/"
    excluded = repository.config.excluded
    folders = {
        path[len(prefix) :].split("/", 1)[0]
        for path in repository.files
        if path.startswith(prefix) and "/" in path[len(prefix) :] and not matches_any(excluded, path)
    }
    folders |= {
        path[len(prefix) :]
        for path in repository.paths
        if path.startswith(prefix)
        and "/" not in path[len(prefix) :]
        and repository.is_directory(path)
        and not matches_any(excluded, path)
        and not any(file.startswith(path + "/") for file in repository.files)
    }
    return sorted(folders)


def check_capabilities(repository: Repository) -> Iterator[Finding]:
    for capability in capability_folders(repository):
        folder = f"{SPECIFICATION_ROOT}/{capability}"
        readme = f"{folder}/README.md"
        document = repository.document(readme)
        if document is None:
            yield finding(folder, 1, "KB-CAPABILITY", f"capability folder {folder} lacks README.md")
            continue
        required = ENGINEERING_HEADINGS if capability == ENGINEERING_CAPABILITY else CAPABILITY_HEADINGS
        yield from check_heading_order(document, required)


def check_heading_order(document: Document, required: tuple[str, ...]) -> Iterator[Finding]:
    headings = [heading for heading in document.headings if heading.level == 2]
    position = 0
    for text in required:
        match = next((index for index in range(position, len(headings)) if headings[index].text == text), None)
        if match is not None:
            position = match + 1
            continue
        earlier = next((heading for heading in headings[:position] if heading.text == text), None)
        if earlier is None:
            yield finding(document.path, 1, "KB-CAPABILITY", f"lacks ## {text}")
        else:
            yield finding(document.path, earlier.line, "KB-CAPABILITY", f"## {text} is out of order")


def capability_parts(path: str) -> tuple[str, str] | None:
    prefix = SPECIFICATION_ROOT + "/"
    if not path.startswith(prefix):
        return None
    capability, separator, inner = path[len(prefix) :].partition("/")
    if not separator:
        return None
    return capability, inner


def check_topics(repository: Repository) -> Iterator[Finding]:
    for path in repository.content:
        parts = capability_parts(path)
        if parts is None:
            continue
        _, inner = parts
        if inner == "README.md" or inner.startswith("stories/"):
            continue
        document = repository.document(path)
        if document is None:
            continue
        prefix = "../" * inner.count("/")
        expected = re.compile(
            r"^\[[^\]]+\]\("
            + re.escape(prefix + "README.md")
            + r"\) · \[System specification\]\("
            + re.escape(prefix + "../README.md")
            + r"\)$"
        )
        breadcrumb_line = line_after_title(document)
        if breadcrumb_line is None or not expected.match(document.lines[breadcrumb_line - 1].rstrip()):
            line = breadcrumb_line or 1
            yield finding(
                path,
                line,
                "KB-TOPIC",
                f"lacks the breadcrumb [<Capability>]({prefix}README.md) · "
                f"[System specification]({prefix}../README.md) on the line after the # title",
            )


def line_after_title(document: Document) -> int | None:
    title = next((heading for heading in document.headings if heading.level == 1), None)
    if title is None:
        return None
    for number in range(title.line + 1, len(document.lines) + 1):
        if document.lines[number - 1].strip():
            return number
    return None


def check_source_map(repository: Repository) -> Iterator[Finding]:
    if not repository.config.source_areas:
        return
    document = repository.document(IMPLEMENTATION_MAP)
    entries = mapped_entries(document) if document is not None else set()
    globs = compile_valid_globs(entries)
    for path in sorted(repository.paths):
        if is_planned_or_excluded(repository, path) or not matches_any(repository.config.source_areas, path):
            continue
        if path in entries or matches_any(globs, path):
            continue
        yield finding(path, 1, "KB-MAP", f"source area {path} is absent from {IMPLEMENTATION_MAP}")


def mapped_entries(document: Document) -> set[str]:
    entries: set[str] = set()
    for number, line in enumerate(document.lines, start=1):
        if number in document.code_lines:
            continue
        for match in CODE_SPAN_PATTERN.finditer(line):
            entry = normalize_path(match.group(2))
            if entry:
                entries.add(entry)
    return entries


def link_counts(repository: Repository, sources: Iterable[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for source in sources:
        for link in repository.links(source):
            if not link.outside:
                counts[link.path] += 1
    return counts


def check_decision_records(repository: Repository) -> Iterator[Finding]:
    prefix = ADR_ROOT + "/"
    records = sorted(
        path
        for path in repository.files
        if path.startswith(prefix) and path != ADR_INDEX and not matches_any(repository.config.excluded, path)
    )
    if not records:
        return
    content = set(repository.content)
    index_counts = link_counts(repository, [ADR_INDEX] if ADR_INDEX in content else [])
    capability_readmes = [
        f"{SPECIFICATION_ROOT}/{capability}/README.md"
        for capability in capability_folders(repository)
        if f"{SPECIFICATION_ROOT}/{capability}/README.md" in content
    ]
    capability_counts = link_counts(repository, capability_readmes)
    for path in records:
        if not ADR_NAME_PATTERN.match(path[len(prefix) :]):
            yield finding(path, 1, "KB-ADR", "file name does not match NNNN-<slug>.md")
        if not path.endswith(".md"):
            continue
        document = repository.document(path)
        if document is not None and not any(line.startswith("Governs ") for line in document.lines):
            yield finding(path, 1, "KB-ADR", "lacks a line starting with Governs")
        if index_counts[path] != 1:
            yield finding(
                path, 1, "KB-ADR", f"linked {index_counts[path]} times from {ADR_INDEX}; expected exactly once"
            )
        if capability_counts[path] != 1:
            yield finding(
                path,
                1,
                "KB-ADR",
                f"linked {capability_counts[path]} times from capability README.md files; expected exactly once",
            )


def check_history(repository: Repository) -> Iterator[Finding]:
    config = repository.config
    for path in repository.content:
        if matches_any(config.history_homes, path):
            continue
        document = repository.document(path)
        if document is None:
            continue
        external = matches_any(config.external_state, path)
        for number, (line, prose) in enumerate(zip(document.lines, document.prose), start=1):
            stripped = line.strip()
            if external and stripped.startswith("Last verified:"):
                continue
            for match in HISTORY_PATTERN.finditer(prose):
                yield finding(path, number, "KB-HISTORY", f'history wording "{match.group(0)}"')
            for match in DATE_PATTERN.finditer(prose):
                yield finding(path, number, "KB-HISTORY", f'date "{match.group(0)}"')
            if config.ticket_key_pattern is not None and not stripped.startswith("Origin:"):
                for match in config.ticket_key_pattern.finditer(prose):
                    yield finding(path, number, "KB-HISTORY", f'ticket key "{match.group(0)}"')


def check_stamps(repository: Repository) -> Iterator[Finding]:
    for path in repository.content:
        if not matches_any(repository.config.external_state, path):
            continue
        document = repository.document(path)
        if document is None:
            continue
        if not any(STAMP_PATTERN.match(line) for line in document.lines):
            yield finding(path, 1, "KB-STAMP", "external-state page lacks a line Last verified: YYYY-MM-DD")


def normalize_story_id(story_id: str) -> str:
    return story_id.upper().replace("_", "-")


def defined_story_ids(repository: Repository) -> set[str]:
    defined: set[str] = set()
    for path in repository.content:
        document = repository.document(path)
        if document is None:
            continue
        for heading in document.headings:
            match = STORY_HEADING_PATTERN.match(heading.text) if heading.level == 4 else None
            if match:
                defined.add(normalize_story_id(match.group(1)))
    return defined


def is_planned_or_excluded(repository: Repository, path: str) -> bool:
    return is_under(path, PLANS_PREFIX.rstrip("/")) or matches_any(repository.config.excluded, path)


def is_under(path: str, root: str) -> bool:
    return not root or path == root or path.startswith(root + "/")


def read_text_file(path: Path) -> str | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace")


def check_story_citations(repository: Repository) -> Iterator[Finding]:
    config = repository.config
    if not config.user_facing or not config.test_roots or not config.story_citation_patterns:
        return
    defined = defined_story_ids(repository)
    for path in sorted(repository.files):
        if is_planned_or_excluded(repository, path) or not any(is_under(path, root) for root in config.test_roots):
            continue
        text = read_text_file(repository.root / path)
        if text is None:
            continue
        for number, line in enumerate(split_lines(text), start=1):
            for story_id in sorted(cited_story_ids(line, config.story_citation_patterns)):
                if story_id not in defined:
                    yield finding(
                        path, number, "KB-STORY", f"cites {story_id}, which no #### {story_id} — heading defines"
                    )


def cited_story_ids(line: str, patterns: Iterable[re.Pattern[str]]) -> set[str]:
    readings = (line, line.replace("_", "-")) if "_" in line else (line,)
    return {
        normalize_story_id(match.group(1))
        for reading in readings
        for pattern in patterns
        for match in pattern.finditer(reading)
        if match.group(1) is not None
    }


def check_contracts(repository: Repository) -> Iterator[Finding]:
    if not repository.config.user_facing:
        return
    content = set(repository.content)
    linked = {link.path for link in repository.links(STORIES_INDEX)} if STORIES_INDEX in content else set()
    for path in repository.content:
        parts = capability_parts(path)
        if parts is None or not parts[1].startswith("stories/"):
            continue
        document = repository.document(path)
        if document is None:
            continue
        present = {heading.text for heading in document.headings if heading.level == 2}
        for heading in CONTRACT_HEADINGS:
            if heading not in present:
                yield finding(path, 1, "KB-CONTRACT", f"contract lacks ## {heading}")
        if path not in linked:
            yield finding(path, 1, "KB-CONTRACT", f"contract is not linked from {STORIES_INDEX}")


def check_generated_links(repository: Repository) -> Iterator[Finding]:
    if not repository.config.generated:
        return
    for path in repository.content:
        if repository.is_generated(path):
            continue
        for link in repository.links(path):
            if not link.outside and repository.is_generated(link.path):
                yield finding(path, link.line, "KB-GENERATED", f"links to the generated path {link.path}")


if __name__ == "__main__":
    sys.exit(main())
