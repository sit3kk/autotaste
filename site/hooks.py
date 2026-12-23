"""Builds the site from README.md and docs/ as they are on GitHub."""

import re
from pathlib import Path

from mkdocs.structure.files import File

HERE = Path(__file__).parent
ROOT = HERE.parent
GITHUB = "https://github.com/sit3kk/autotaste/blob/main/"


def on_files(files, config):
    readme = (ROOT / "README.md").read_text("utf-8")
    readme = re.sub(r"\]\((?!https?:|docs/|#)", f"]({GITHUB}", readme)
    readme = re.sub(r'(\]\(|src=")docs/', r"\1", readme)
    files.append(File.generated(config, "index.md", content=readme))
    for name in ("site.css", "player.js"):
        files.append(File.generated(config, name, abs_src_path=str(HERE / name)))
    return files


def on_page_markdown(markdown, page, config, files):
    markdown = re.sub(r"\]\(\.\./", f"]({GITHUB}", markdown)
    return markdown.replace(".mp3?raw=true", ".mp3")
