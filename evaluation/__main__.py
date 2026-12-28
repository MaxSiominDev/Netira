import argparse
import asyncio
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from netira.config import ConfigurationError, Settings
from netira.taxonomy import load_taxonomy

from .dataset import load_dataset
from .report import render
from .runner import Rates, Run, evaluate
from .scoring import score

ROOT = Path("data/evaluation")


def _read(path: Path) -> Run:
    if not path.exists() and len(path.parts) == 1:
        path = ROOT / path
    if path.is_dir():
        path = path / "run.json"
    return Run.model_validate_json(path.read_bytes())


def _output(path: Path | None) -> Path:
    folder = path or ROOT / uuid4().hex
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    return folder


def _run(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    taxonomy = load_taxonomy(args.taxonomy)
    dataset.validate_taxonomy(taxonomy)
    settings = Settings(
        **{
            k: v
            for k, v in {
                "llm_model": args.model,
                "classification_batch_size": args.batch_size,
            }.items()
            if v is not None
        }
    )
    settings.check_tool_support()
    settings.llm_credentials()
    rates = None
    if args.rates:
        rates = Rates(input_per_million=args.rates[0], output_per_million=args.rates[1])
    folder = _output(args.output)
    result = asyncio.run(
        evaluate(
            dataset,
            taxonomy,
            settings,
            rates=rates,
            dataset_name=Path(args.dataset).name,
        )
    )
    (folder / "run.json").write_text(result.model_dump_json(), encoding="utf-8")
    (folder / "report.html").write_text(render(result), encoding="utf-8")
    data = score(result)
    print(
        f"Answered {data.answered}/{data.total} posts. Report in {folder / 'report.html'}"
    )
    for stage, error in result.errors.items():
        print(f"{stage}: {error}")
    return 1 if result.errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation")
    commands = parser.add_subparsers(required=True, dest="command")
    run = commands.add_parser(
        "run", help="Send fixture texts to the configured model provider"
    )
    run.add_argument(
        "--dataset",
        default="regression",
        help="regression (default), holdout or a fixture directory",
    )
    run.add_argument("--taxonomy", type=Path)
    run.add_argument("--model")
    run.add_argument("--batch-size", type=int)
    run.add_argument(
        "--rates",
        type=float,
        nargs=2,
        metavar=("INPUT", "OUTPUT"),
        help="Estimated USD per million tokens",
    )
    compare = commands.add_parser("compare", help="Compare two saved runs offline")
    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)
    for command in (run, compare):
        command.add_argument("--output", type=Path, help="New directory for results")
    args = parser.parse_args()
    try:
        if args.command == "run":
            return _run(args)
        html = render(_read(args.first), _read(args.second))
        path = _output(args.output) / "comparison.html"
        path.write_text(html, encoding="utf-8")
        print(path)
        return 0
    except ValidationError as error:
        issue = error.errors(include_input=False, include_context=False)[0]
        parser.error(f"Invalid {error.title} {issue['loc']}: {issue['msg']}")
    except (OSError, ValueError, ConfigurationError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
