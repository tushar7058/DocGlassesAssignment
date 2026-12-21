"""CLI entrypoint for running a local clinical note inference request."""

from __future__ import annotations

import argparse
import json

from src.inference import LocalLLMClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Local clinical note generation CLI")
    parser.add_argument(
        "--dialogue",
        required=True,
        help="Doctor-patient conversation transcript",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="Loopback URL for llama-server or Ollama",
    )
    parser.add_argument(
        "--model",
        default="clinical-notes",
        help="Model name configured on the local server",
    )
    args = parser.parse_args()

    client = LocalLLMClient(base_url=args.base_url, model=args.model)
    result = client.generate_note(args.dialogue)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
