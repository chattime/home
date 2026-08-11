"""Transcript renderers."""

from voicedecode.render.json_out import render_json
from voicedecode.render.markdown import render_markdown
from voicedecode.render.subtitles import render_srt, render_vtt

RENDERERS = {
    "md": render_markdown,
    "markdown": render_markdown,
    "json": render_json,
    "srt": render_srt,
    "vtt": render_vtt,
}


def render(transcript, fmt: str) -> str:
    """Render a transcript in the named format."""
    try:
        renderer = RENDERERS[fmt.lower().lstrip(".")]
    except KeyError:
        known = ", ".join(sorted(set(RENDERERS)))
        raise ValueError(f"Unknown format {fmt!r}. Known formats: {known}") from None
    return renderer(transcript)


__all__ = ["RENDERERS", "render", "render_json", "render_markdown", "render_srt", "render_vtt"]
