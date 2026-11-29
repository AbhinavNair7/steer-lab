"""Generate browser contracts from Pydantic; tests detect stale generated artifacts."""

import json
from pathlib import Path
from typing import Any

from .protocol import CLIENT, SERVER


def ts_type(node: dict[str, Any]) -> str:
    if "$ref" in node:
        return str(node["$ref"]).rsplit("/", 1)[-1]
    if "const" in node:
        return json.dumps(node["const"])
    if "enum" in node:
        return " | ".join(json.dumps(v) for v in node["enum"])
    for union in ("oneOf", "anyOf"):
        if union in node:
            return "(" + " | ".join(ts_type(v) for v in node[union]) + ")"
    kind = node.get("type")
    if kind in ("number", "integer"):
        return "number"
    if kind in ("string", "boolean", "null"):
        return str(kind)
    if kind == "array":
        return f"Array<{ts_type(node['items'])}>"
    if kind == "object":
        if "properties" not in node:
            return f"Record<string, {ts_type(node.get('additionalProperties', {}))}>"
        required = node.get("required", [])
        return (
            "{ "
            + " ".join(
                f"{key}{'' if key in required else '?'}: {ts_type(value)};"
                for key, value in node["properties"].items()
            )
            + " }"
        )
    return "unknown"


def artifacts() -> dict[str, str]:
    client = CLIENT.json_schema()
    server = SERVER.json_schema(mode="serialization")
    definitions = {**client.get("$defs", {}), **server.get("$defs", {})}
    types = "// Generated from steer_lab.protocol; edit Python and regenerate.\n"
    types += "\n".join(
        f"export type {key} = {ts_type(value)};" for key, value in definitions.items()
    )
    types += f"\nexport type ClientMessage = {ts_type(client)};\nexport type ServerEvent = {ts_type(server)};\n"
    return {
        "protocol.ts": types,
        "server.schema.json": json.dumps(server, indent=2) + "\n",
    }


def main() -> None:
    target = Path(__file__).resolve().parents[3] / "web/src/lib"
    target.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts().items():
        (target / name).write_text(content)


if __name__ == "__main__":
    main()
