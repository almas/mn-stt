from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import argparse
import json


def cmd_stt(args):
    from stt.mnstt import Transcriber, to_srt

    s = Transcriber(backend="ct2", device="cpu" if args.cpu else "cuda")
    multi = len(args.audio) > 1

    for path in args.audio:
        if multi:
            print(f"# {path}")

        r = s.transcribe(path)

        if args.json:
            print(json.dumps(r, ensure_ascii=False))
        elif args.srt:
            print(to_srt(r["segments"]))
        else:
            print(r["text"])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    stt = sub.add_parser("stt")
    stt.add_argument("audio", nargs="+")
    stt.add_argument("--srt", action="store_true")
    stt.add_argument("--json", action="store_true")
    stt.add_argument("--cpu", action="store_true")
    stt.set_defaults(func=cmd_stt)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
