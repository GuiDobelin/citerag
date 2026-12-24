import json
import secrets
from pathlib import Path
from typing import cast

import httpx
import typer

from citerag.auth import DEFAULT_TENANT, hash_key, validate_tenant
from citerag.config import Settings
from citerag.evaluation import DatasetError, EvalReport, evaluate, load_dataset
from citerag.llm import GenerationError
from citerag.logs import configure_logging
from citerag.models import Answer, Citation, Done, RetrievalMode, TextDelta, Usage
from citerag.pipeline import RAG, RETRIEVAL_MODES

app = typer.Typer(
    help="Answers about your documents, with citations you can check.", no_args_is_help=True
)


@app.callback()
def main(
    ctx: typer.Context,
    tenant: str = typer.Option(
        DEFAULT_TENANT,
        "--tenant",
        envvar="CITERAG_TENANT",
        help="Tenant whose index ingest, ask, list, delete and eval work on, and the "
        "default tenant of keygen.",
    ),
):
    # Validated by the commands that use it, so a bad CITERAG_TENANT doesn't stop `serve`.
    ctx.obj = tenant


def _valid_tenant(name: str, param_hint: str) -> str:
    try:
        return validate_tenant(name)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint=param_hint) from None


def _rag(ctx: typer.Context) -> RAG:
    """The RAG over the index of the tenant chosen with `--tenant`."""
    return RAG.from_settings(tenant=_valid_tenant(ctx.obj, "'--tenant'"))


def _is_url(arg: str) -> bool:
    return arg.strip().lower().startswith(("http://", "https://"))


@app.command()
def ingest(
    ctx: typer.Context,
    sources: list[str] = typer.Argument(..., help="Files, folders or http(s) URLs to index."),
):
    """Index files, folders and web pages into the local store.

    Exits with status 1 if nothing could be indexed."""
    # Check every local path before indexing anything, so a typo doesn't leave half a batch.
    missing = [s for s in sources if not _is_url(s) and not Path(s).exists()]
    if missing:
        raise typer.BadParameter(
            f"Path '{_one_line(missing[0])}' does not exist.", param_hint="SOURCES"
        )
    rag = _rag(ctx)
    indexed = 0
    for source in sources:
        if _is_url(source):
            indexed += _ingest_one(rag, source.strip())
            continue
        path = Path(source)
        for f in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if f.is_file():
                indexed += _ingest_one(rag, f)
    if not indexed:
        typer.secho("Nothing was indexed.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)


def _ingest_one(rag: RAG, source: str | Path) -> bool:
    """Index one file or URL and print the outcome. Returns whether it was indexed."""
    label = _one_line(str(source))
    try:
        if isinstance(source, Path):
            info = rag.ingest(source.name, source.read_bytes())
        else:
            info = rag.ingest_url(source)
    # ValueError covers unsupported files and URL fetch errors; OSError an unreadable file.
    except (ValueError, OSError) as exc:
        typer.secho(f"skipped  {label}: {_one_line(str(exc))}", fg=typer.colors.YELLOW)
        return False
    if isinstance(source, str) and info.source != _normalized(source):
        # A redirected URL is stored under its final address, which `list` will show.
        label += f" -> {_one_line(info.source)}"
    typer.echo(f"indexed  {label}  ({info.chunks} chunks, id={info.doc_id})")
    return True


def _normalized(url: str) -> str:
    """The URL as the fetcher reports it when there is no redirect."""
    try:
        return str(httpx.URL(url))
    except httpx.InvalidURL:
        return url


# C0/C1 control characters except tab and newline, so text from indexed documents can't send
# escape sequences to the user's terminal.
_CONTROL_CHARS = dict.fromkeys(
    c for c in [*range(0x20), *range(0x7F, 0xA0)] if c not in (0x09, 0x0A)
)


def _printable(text: str) -> str:
    return text.translate(_CONTROL_CHARS)


def _one_line(text: str) -> str:
    """`_printable`, with line breaks folded to spaces so a value prints on a single line."""
    return " ".join(_printable(text).splitlines())


class _StreamPrinter:
    """Echo answer deltas as they arrive, trimmed like `Answer.answer`: leading whitespace is
    dropped and trailing whitespace is held back until more text follows it."""

    def __init__(self) -> None:
        self._started = False
        self._held = ""

    def write(self, text: str) -> None:
        text = _printable(text)
        if not self._started:
            text = text.lstrip()
            if not text:
                return
            self._started = True
        body = text.rstrip()
        if body:
            typer.echo(self._held + body, nl=False)
            self._held = text[len(body) :]
        else:
            self._held += text

    def end(self) -> None:
        """Terminate a partial line, e.g. before an error message."""
        if self._started:
            typer.echo()


def _print_sources(citations: list[Citation]) -> None:
    if not citations:
        return
    typer.echo("\nSources:")
    for i, c in enumerate(citations, start=1):
        where = _printable(f"{c.source}, p. {c.page}" if c.page else c.source)
        quote = _printable(" ".join(c.quote.split()))[:160]
        typer.echo(f'  [{i}] {where}: "{quote}"')


def _print_usage(usage: Usage | None) -> None:
    if usage is None:
        return
    if usage.cost_usd is None:
        cost = "cost unknown"
    elif 0 < usage.cost_usd < 0.0001:
        cost = "<$0.0001"
    else:
        cost = f"~${usage.cost_usd:.4f}"
    typer.secho(
        f"{usage.input_tokens:,} input + {usage.output_tokens:,} output tokens · {cost}",
        dim=True,
    )


def _ask_streaming(
    rag: RAG, question: str, top_k: int | None, mode: RetrievalMode | None
) -> Answer:
    printer = _StreamPrinter()
    try:
        for event in rag.ask_stream(question, top_k, mode=mode):
            if isinstance(event, TextDelta):
                printer.write(event.text)
            elif isinstance(event, Done):
                typer.echo()  # the answer's final newline, as with `--no-stream`
                return event.answer
        raise GenerationError("The answer stream ended unexpectedly.")
    except BaseException:
        printer.end()
        raise


def _check_mode(mode: str | None, allowed: tuple[str, ...]) -> None:
    if mode is not None and mode not in allowed:
        raise typer.BadParameter(f"must be one of {', '.join(allowed)}", param_hint="'--mode'")


@app.command()
def ask(
    ctx: typer.Context,
    question: str,
    top_k: int = typer.Option(None, min=1, help="Number of chunks to retrieve."),
    stream: bool = typer.Option(
        True, "--stream/--no-stream", help="Print the answer as it is generated."
    ),
    mode: str | None = typer.Option(
        None, "--mode", help="Retrieval mode: vector, keyword, or hybrid."
    ),
    usage: bool = typer.Option(False, "--usage", help="Show token usage and estimated cost."),
):
    """Ask a question about the indexed documents."""
    _check_mode(mode, RETRIEVAL_MODES)
    rag = _rag(ctx)
    try:
        if stream:
            answer = _ask_streaming(rag, question, top_k, mode)
        else:
            answer = rag.ask(question, top_k, mode=mode)
            typer.echo(_printable(answer.answer).strip())
    except GenerationError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    if usage:
        _print_usage(answer.usage)
    _print_sources(answer.citations)


@app.command("list")
def list_documents(ctx: typer.Context):
    """List the indexed documents."""
    docs = _rag(ctx).documents()
    if not docs:
        typer.echo("No documents indexed.")
        return
    for d in docs:
        typer.echo(f"{_one_line(d.doc_id)}  {_one_line(d.source)}  ({d.chunks} chunks)")


@app.command()
def delete(
    ctx: typer.Context,
    doc_id: str = typer.Argument(..., help="Id of the document, as shown by `list`."),
):
    """Remove a document from the index."""
    if not _rag(ctx).delete(doc_id):
        typer.secho(f"No document with id '{_one_line(doc_id)}'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    typer.echo(f"deleted  {_one_line(doc_id)}")


def _print_eval_table(reports: list[EvalReport]) -> None:
    k = reports[0].k
    headers = ("Mode", f"Recall@{k}", f"MRR@{k}", f"nDCG@{k}", f"Hit rate@{k}")
    rows = [
        (r.mode, f"{r.recall:.3f}", f"{r.mrr:.3f}", f"{r.ndcg:.3f}", f"{r.hit_rate:.3f}")
        for r in reports
    ]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    typer.echo("  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)).rstrip())
    typer.echo("  ".join("-" * w for w in widths))
    for row in rows:
        typer.echo("  ".join(val.ljust(w) for val, w in zip(row, widths, strict=True)).rstrip())
    n = reports[0].questions
    typer.echo(f"\n{n} question{'' if n == 1 else 's'}")
    if reports[0].reranked:
        typer.echo("Hits were reranked (CITERAG_RERANKER), so the scores include the reranker.")


def _print_eval_details(reports: list[EvalReport]) -> None:
    for report in reports:
        missed = [r for r in report.results if not r.hit]
        if not missed:
            continue
        typer.echo(f"\nMissed ({report.mode}):")
        for case in missed:
            label = _one_line(case.id) if case.id else _one_line(case.question)
            got = ", ".join(dict.fromkeys(_one_line(h.source) for h in case.retrieved)) or "(none)"
            typer.echo(f"  - {label}: retrieved [{got}]")


@app.command("eval")
def eval_command(
    ctx: typer.Context,
    dataset: Path = typer.Argument(..., help="Path to a JSON Lines evaluation dataset."),
    k: int | None = typer.Option(
        None, "--k", min=1, help="Number of top hits to score [default: CITERAG_TOP_K]."
    ),
    mode: str | None = typer.Option(
        None,
        "--mode",
        help="Retrieval mode: vector, keyword, hybrid, or all [default: CITERAG_RETRIEVAL_MODE].",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Print a JSON array with one report per mode."
    ),
    details: bool = typer.Option(
        False, "--details", help="List missed questions and retrieved sources."
    ),
):
    """Score retrieval quality against a labelled JSON Lines dataset.

    Exits with status 1 if the dataset is missing or malformed."""
    _check_mode(mode, (*RETRIEVAL_MODES, "all"))

    try:
        cases = load_dataset(dataset)
    except (DatasetError, OSError) as exc:
        typer.secho(_one_line(str(exc)), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc

    rag = _rag(ctx)
    indexed_sources = {d.source for d in rag.documents()}
    for source in dict.fromkeys(p.source for case in cases for p in case.relevant):
        if source not in indexed_sources:
            typer.secho(
                f"warning: source '{_one_line(source)}' is not indexed.",
                fg=typer.colors.YELLOW,
                err=True,
            )

    # `_check_mode` has narrowed `mode` to a retrieval mode, "all" or None.
    modes = RETRIEVAL_MODES if mode == "all" else (cast(RetrievalMode | None, mode),)
    reports = [evaluate(rag, cases, k=k, mode=m) for m in modes]

    if as_json:
        # Always an array, so scripts don't have to special-case `--mode all`.
        typer.echo(json.dumps([r.model_dump(mode="json") for r in reports], indent=2))
        return

    _print_eval_table(reports)
    if details:
        _print_eval_details(reports)


@app.command()
def keygen(
    ctx: typer.Context,
    tenant: str | None = typer.Argument(
        None, help="Tenant the key belongs to [default: --tenant, or default]."
    ),
):
    """Generate an API key and its CITERAG_API_KEYS entry.

    Give the key to the client and add the entry to CITERAG_API_KEYS.
    The entry holds only the key's SHA-256; the key itself is not stored anywhere."""
    if tenant is None:
        tenant = _valid_tenant(ctx.obj, "'--tenant'")
    else:
        _valid_tenant(tenant, "TENANT")
    key = secrets.token_urlsafe(32)
    typer.echo(f"key:    {key}")
    typer.echo(f"entry:  {tenant}:{hash_key(key)}")


@app.command()
def serve(ctx: typer.Context, host: str = "127.0.0.1", port: int = 8000, reload: bool = False):
    """Run the HTTP API."""
    import uvicorn

    if ctx.obj != DEFAULT_TENANT:
        typer.secho(
            "warning: --tenant is ignored by serve; the API picks the tenant from the API key.",
            fg=typer.colors.YELLOW,
            err=True,
        )

    # The app configures logging at startup (CITERAG_LOG_LEVEL/CITERAG_LOG_FORMAT). For JSON,
    # do it now and keep uvicorn from installing its text handlers, so that its first lines
    # ("Started server process") are JSON too.
    settings = Settings()
    options: dict = {"log_level": settings.log_level.lower()}
    if settings.log_format == "json":
        configure_logging(settings.log_level, settings.log_format)
        options["log_config"] = None
    uvicorn.run("citerag.api:app", host=host, port=port, reload=reload, **options)


if __name__ == "__main__":
    app()
