import argparse

from .server import launch


def main() -> None:
    parser = argparse.ArgumentParser(prog="opencv-studio",
                                     description="Start OpenCV Studio in your browser.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open a browser tab automatically")
    parser.add_argument("--plugins", action="append", default=[], metavar="FOLDER",
                        help="extra folder with custom function files (can be repeated)")
    parser.add_argument("--no-code", action="store_true",
                        help="turn off Python code steps and editing custom functions "
                             "(e.g. for a shared server)")
    args = parser.parse_args()
    launch(port=args.port, host=args.host, open_browser=not args.no_browser, block=True,
           plugin_dirs=args.plugins, allow_code=not args.no_code)


if __name__ == "__main__":
    main()
