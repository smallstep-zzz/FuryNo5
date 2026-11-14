"""Command line for packaging a prepared FuryNo5 model."""
import argparse

from .package import build
from fxbex.package import PackageError


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Directory of compiled model assets")
    parser.add_argument("-o", "--output", required=True, help="Destination .fxbx file")
    parser.add_argument("--standalone", action="store_true", help="Include referenced weights")
    parser.add_argument("--source-model", help="Original Hugging Face model ID or URL")
    parser.add_argument("--source-revision", help="Original checkpoint revision")
    args = parser.parse_args(argv)
    try:
        print(build(args.source, args.output, args.standalone,
                    source_url=args.source_model, source_revision=args.source_revision))
    except (OSError, ValueError, PackageError) as error:
        parser.exit(1, f"FuryNo5: {error}\n")


if __name__ == "__main__":
    main()
