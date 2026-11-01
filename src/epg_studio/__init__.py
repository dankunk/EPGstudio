"""EPG Studio: EPG signal browsing, annotation, model training and prediction."""

__version__ = "0.2.5"


def main() -> None:
    from .app import main as _main
    _main()
