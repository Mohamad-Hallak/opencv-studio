import argparse

from .server import launch


def main() -> None:
    parser = argparse.ArgumentParser(prog="opencv-studio",
                                     description="Start OpenCV Studio in your browser.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open a browser tab automatically")
    args = parser.parse_args()
    launch(port=args.port, host=args.host, open_browser=not args.no_browser, block=True)


if __name__ == "__main__":
    main()
