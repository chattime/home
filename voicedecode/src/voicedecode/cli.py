"""Command-line interface — a thin wrapper over the library."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from voicedecode.cache import ResponseCache
from voicedecode.config import InsecureDeployment, MissingAPIKey, load_settings
from voicedecode.models import LANGUAGE_NAMES
from voicedecode.pipeline import PipelineOptions, transcribe_file
from voicedecode.providers import get_provider
from voicedecode.providers.base import ProviderError
from voicedecode.render import render
from voicedecode.render.json_out import load_json

app = typer.Typer(
    add_completion=False,
    help="Transcribe multilingual meetings (Malaysian English, Malay, Mandarin, Cantonese).",
    no_args_is_help=True,
)
console = Console()
error_console = Console(stderr=True)


def _fail(message: str) -> None:
    error_console.print(f"[bold red]Error:[/] {message}")
    raise typer.Exit(code=1)


def _infer_format(output: Path | None, explicit: str | None) -> str:
    if explicit:
        return explicit
    if output is not None and output.suffix:
        return output.suffix.lstrip(".")
    return "md"


@app.command()
def transcribe(
    audio: Annotated[Path, typer.Argument(help="Audio or video file to transcribe.")],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Where to write. Defaults to stdout.")
    ] = None,
    fmt: Annotated[
        str | None, typer.Option("--format", "-f", help="md, json, srt, or vtt.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="Override the Gemini model.")] = None,
    no_summary: Annotated[
        bool, typer.Option("--no-summary", help="Skip the summary stage.")
    ] = False,
    no_translate: Annotated[
        bool, typer.Option("--no-translate", help="Skip English translation.")
    ] = False,
) -> None:
    """Transcribe a recording with speakers, language tags, and translation."""
    if not audio.exists():
        _fail(f"No such file: {audio}")

    settings = load_settings()
    options = PipelineOptions(
        model=model,
        translate=not no_translate,
        summarize=not no_summary,
    )

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=error_console,
            transient=True,
        ) as progress:
            task = progress.add_task("Starting", total=1.0)

            def report(message: str, fraction: float) -> None:
                progress.update(task, description=message, completed=fraction)

            transcript = transcribe_file(audio, settings, options, progress=report)
    except MissingAPIKey as exc:
        _fail(str(exc))
    except ProviderError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001
        _fail(f"{type(exc).__name__}: {exc}")

    rendered = render(transcript, _infer_format(output, fmt))
    if output is None:
        console.print(rendered, markup=False, highlight=False)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        languages = ", ".join(LANGUAGE_NAMES.get(c, c) for c in transcript.languages_detected)
        error_console.print(
            f"[green]Wrote[/] {output} — {len(transcript.segments)} segments, "
            f"{len(transcript.speakers)} speakers, languages: {languages}"
        )


@app.command()
def models() -> None:
    """List the Gemini models this API key can access."""
    settings = load_settings()
    try:
        available = get_provider("gemini", settings).list_models()
    except MissingAPIKey as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001
        _fail(f"Could not list models: {exc}")

    table = Table(title="Available models")
    table.add_column("Model")
    table.add_column("Current", justify="center")
    for name in available:
        table.add_row(name, "*" if name == settings.model else "")
    console.print(table)
    console.print(f"\nConfigured model: [bold]{settings.model}[/]")
    if settings.model not in available:
        console.print(
            f"[yellow]Warning:[/] {settings.model} is not in this list. "
            "Set VOICEDECODE_MODEL in .env to one of the above."
        )


@app.command(name="render")
def render_command(
    transcript_json: Annotated[Path, typer.Argument(help="A transcript .json file.")],
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    fmt: Annotated[str | None, typer.Option("--format", "-f", help="md, json, srt, vtt.")] = None,
) -> None:
    """Re-render a saved transcript in another format. No API key needed."""
    if not transcript_json.exists():
        _fail(f"No such file: {transcript_json}")
    try:
        transcript = load_json(transcript_json.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        _fail(f"Could not read transcript: {exc}")

    rendered = render(transcript, _infer_format(output, fmt))
    if output is None:
        console.print(rendered, markup=False, highlight=False)
    else:
        output.write_text(rendered, encoding="utf-8")
        error_console.print(f"[green]Wrote[/] {output}")


@app.command()
def demo(
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    fmt: Annotated[str | None, typer.Option("--format", "-f")] = None,
) -> None:
    """Render a built-in code-switching sample. Works offline, no API key."""
    from voicedecode.render.markdown import demo_transcript

    rendered = render(demo_transcript(), _infer_format(output, fmt))
    if output is None:
        console.print(rendered, markup=False, highlight=False)
    else:
        output.write_text(rendered, encoding="utf-8")
        error_console.print(f"[green]Wrote[/] {output}")


@app.command(name="clear-cache")
def clear_cache() -> None:
    """Delete cached provider responses."""
    settings = load_settings()
    removed = ResponseCache(settings.cache_dir).clear()
    console.print(f"Removed {removed} cached response(s) from {settings.cache_dir}")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    proxy_headers: Annotated[
        bool,
        typer.Option(
            "--proxy-headers/--no-proxy-headers",
            help="Trust X-Forwarded-* headers. Enable only behind a reverse proxy.",
        ),
    ] = False,
) -> None:
    """Start the web interface."""
    import uvicorn

    settings = load_settings()
    try:
        # Fails closed: refuses to expose an unauthenticated instance beyond
        # localhost rather than silently serving the world.
        settings.verify_deployable(host=host)
    except InsecureDeployment as exc:
        _fail(str(exc))

    local = host in {"127.0.0.1", "localhost", "::1"}
    scheme = "http" if local or not settings.secure_cookies else "https"
    console.print(f"voicedecode web UI on [bold]{scheme}://{host}:{port}[/]")
    if not settings.auth_enabled:
        console.print("[yellow]No password set[/] — local use only, do not expose this.")

    uvicorn.run(
        "voicedecode.web.app:app",
        host=host,
        port=port,
        log_level="info",
        # Without these, every request appears to come from the proxy and the
        # login throttle would lock out all users at once.
        proxy_headers=proxy_headers,
        forwarded_allow_ips="*" if proxy_headers else None,
    )


if __name__ == "__main__":
    app()
