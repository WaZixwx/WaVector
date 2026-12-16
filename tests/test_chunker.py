"""Tests for multi-language structure-aware chunking."""

from __future__ import annotations

from pathlib import Path

from wavector.code_index.chunker import chunk_file, format_chunk_for_embedding, iter_files


def test_code_preserves_top_preamble_and_rust_symbols(tmp_path: Path) -> None:
    src = tmp_path / "lib.rs"
    src.write_text(
        "\n".join(
            [
                "use std::collections::HashMap;",
                "const MAX_RETRY: usize = 3;",
                "",
                "pub(crate) async fn handle_auth(token: &str) -> bool {",
                "    !token.is_empty()",
                "}",
                "",
                "impl AuthService for DefaultAuth {",
                "    fn verify(&self) -> bool { true }",
                "}",
            ]
        ),
        encoding="utf-8",
    )
    fhash, chunks = chunk_file(src, tmp_path)
    assert fhash
    symbols = [c.symbol for c in chunks]
    assert "<module>" in symbols
    assert "handle_auth" in symbols
    assert "DefaultAuth" in symbols
    assert "MAX_RETRY" in chunks[0].content
    assert chunks[0].start_line == 1
    assert "File: lib.rs" in format_chunk_for_embedding(chunks[1])


def test_vue_sfc_preserves_template_script_style_and_line_numbers(tmp_path: Path) -> None:
    vue = tmp_path / "ConsentBanner.vue"
    vue.write_text(
        "\n".join(
            [
                "<template>",
                "  <div class='banner'>",
                "    <template v-if='visible'>",
                "      <button @click='accept_all'>Accept Cookies</button>",
                "    </template>",
                "  </div>",
                "</template>",
                "",
                "<script setup lang='ts'>",
                "import { ref } from 'vue';",
                "const visible = ref(true);",
                "",
                "function accept_all() {",
                "  visible.value = false;",
                "}",
                "</script>",
                "",
                "<style scoped>",
                ".banner { color: red; padding: 12px; }",
                "</style>",
            ]
        ),
        encoding="utf-8",
    )
    _, chunks = chunk_file(vue, tmp_path)
    by_sym = {c.symbol: c for c in chunks}
    assert "<template>" in by_sym
    assert "Accept Cookies" in by_sym["<template>"].content
    assert by_sym["<template>"].start_line == 1
    assert by_sym["<template>"].end_line == 7
    assert "accept_all" in by_sym
    assert by_sym["accept_all"].start_line == 13
    assert "<style>" in by_sym


def test_markdown_ignores_fenced_headings_and_builds_breadcrumbs(tmp_path: Path) -> None:
    md = tmp_path / "README.md"
    md.write_text(
        "\n".join(
            [
                "# Guide",
                "Overview paragraph with enough text.",
                "",
                "## Installation",
                "```bash",
                "# This is a bash comment, NOT a markdown heading",
                "echo 'install ok'",
                "```",
                "",
                "### Linux Notes",
                "Run pytest locally.",
            ]
        ),
        encoding="utf-8",
    )
    _, chunks = chunk_file(md, tmp_path)
    symbols = [c.symbol for c in chunks]
    assert "Guide" in symbols
    assert "Guide > Installation" in symbols
    assert "Guide > Installation > Linux Notes" in symbols
    assert not any("bash comment" == (s or "") for s in symbols)


def test_binary_and_escaping_symlink_ignored(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET_KEY = 'do-not-index'\n", encoding="utf-8")

    (repo / "good.py").write_text("def hello_world():\n    return 'hi'\n", encoding="utf-8")
    (repo / "binary.py").write_bytes(b"\x00\x01\x02binary payload")
    (repo / "escape.py").symlink_to(outside)

    discovered = [p.name for p in iter_files(repo)]
    assert "good.py" in discovered
    assert "escape.py" not in discovered
    _, bin_chunks = chunk_file(repo / "binary.py", repo)
    assert bin_chunks == []


def test_wzl_chunking_and_import_graph(tmp_path: Path) -> None:
    from wavector.code_index.graph import build_edges

    src_dir = tmp_path / "bootstrap" / "src"
    src_dir.mkdir(parents=True)
    tokens_wz = src_dir / "tokens.wz"
    tokens_wz.write_text("fn tok_eof() -> i32 / {} { return 0; }\n", encoding="utf-8")
    main_wz = src_dir / "main.wz"
    main_src = "\n".join(
        [
            'import "./tokens.wz";',
            "struct Config { port: i32 }",
            "domain Core { strategy: manual; safety: strict; }",
            "abortive effect Panic { fn halt() -> void / {}; }",
            "theorem zero(x: i32) { x - x == 0 } by ring;",
            "fn main() -> i32 / {} { return 0; }",
        ]
    )
    main_wz.write_text(main_src, encoding="utf-8")

    discovered = {p.name for p in iter_files(tmp_path)}
    assert {"tokens.wz", "main.wz"} <= discovered

    _, chunks = chunk_file(main_wz, tmp_path)
    symbols = {c.symbol for c in chunks}
    assert {"Config", "Core", "Panic", "zero", "main"} <= symbols

    edges = build_edges(
        "WaZiLang",
        "bootstrap/src/main.wz",
        main_src,
        ["bootstrap/src/tokens.wz", "bootstrap/src/main.wz"],
    )
    assert ("WaZiLang", "bootstrap/src/main.wz", "", "bootstrap/src/tokens.wz", "", "imports") in edges
