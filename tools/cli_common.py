"""Shared application CLI conventions; no model or algorithm decisions."""
import argparse
from pathlib import Path
import tempfile


class ArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs["allow_abbrev"] = False
        super().__init__(*args, **kwargs)


def path(value):
    return Path(value).expanduser()


def add_input(parser, **kwargs):
    return parser.add_argument("--input", "-i", type=path, **kwargs)


def add_output(parser, **kwargs):
    return parser.add_argument("--output", "-o", type=path, **kwargs)


def add_config(parser, **kwargs):
    return parser.add_argument("--config", "-c", type=path, **kwargs)


def output_path(value):
    """Resolve parents while keeping a final symlink detectable by the caller."""
    value = Path(value).expanduser().absolute()
    return value.parent.resolve() / value.name


def create_output_dir(output, *, parent, prefix):
    """An explicit output is exact and exclusive; only defaults get a suffix."""
    if output is not None:
        result = output_path(output)
        if result.exists() or result.is_symlink():
            raise FileExistsError(f"Output must not exist: {result}")
        result.mkdir(parents=True, exist_ok=False)
        return result
    parent = Path(parent).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
