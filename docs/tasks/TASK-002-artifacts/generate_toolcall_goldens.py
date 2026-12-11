#!/usr/bin/env python3
"""Generate assistant tool-call parser goldens from the Qwen4 reference.

The reference parser is imported directly from the pack. A deterministic fixture
maps UTF-8 bytes to IDs 0..255 and the five protocol controls to IDs 256..260,
so generation and Rust verification need neither model weights nor a BPE vocab.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

THINK_O = "<think>"
THINK_C = "</think>"
TOOL_CALL_O = "<tool_call>"
TOOL_CALL_C = "</tool_call>"
IM_END = "<|im_end|>"
CONTROLS = (THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C, IM_END)
CONTROL_IDS = {tag: 256 + index for index, tag in enumerate(CONTROLS)}
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PACK = Path.home() / ".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
DEFAULT_OUT = ROOT / "docs/tasks/TASK-002-artifacts/goldens/toolcall_parser.json"


def load_reference(pack: Path):
    source = pack / "encoding_qwen4.py"
    spec = importlib.util.spec_from_file_location("_qwen4_toolcall_reference", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import reference parser from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FixtureTokenizer:
    """Lossless ID fixture implementing the reference TokenizerProtocol."""

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special and text in CONTROL_IDS:
            return [CONTROL_IDS[text]]
        return list(text.encode("utf-8"))

    def decode(self, token_ids: int | list[int], **_: Any) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        reverse = {token_id: tag for tag, token_id in CONTROL_IDS.items()}
        output: list[str] = []
        data = bytearray()

        def flush() -> None:
            if data:
                output.append(data.decode("utf-8"))
                data.clear()

        for token_id in token_ids:
            if token_id in reverse:
                flush()
                output.append(reverse[token_id])
            elif 0 <= token_id <= 255:
                data.append(token_id)
            else:
                raise ValueError(f"unknown fixture token ID: {token_id}")
        flush()
        return "".join(output)


def text_ids(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def control_id(tag: str) -> list[int]:
    return [CONTROL_IDS[tag]]


def function_body(
    name: str,
    parameters: list[tuple[str, str]] | None = None,
    *,
    newline: str = "\n",
) -> str:
    """Render IDs between tool-call controls, including the initial newline."""
    chunks = [newline, "<function=", name, ">", newline]
    for key, raw_value in parameters or []:
        chunks.extend(
            (
                "<parameter=",
                key,
                ">",
                newline,
                raw_value,
                newline,
                "</parameter>",
                newline,
            )
        )
    chunks.extend(("</function>", newline))
    return "".join(chunks)


def assistant_ids(
    content: str = "",
    *,
    reasoning: str | None = None,
    calls: list[str] | None = None,
    terminal: bool = False,
    trailing: str = "",
) -> list[int]:
    ids: list[int] = []
    if reasoning is not None:
        ids += control_id(THINK_O) + text_ids(reasoning) + control_id(THINK_C)
    ids += text_ids(content)
    for call in calls or []:
        ids += control_id(TOOL_CALL_O) + text_ids(call) + control_id(TOOL_CALL_C)
    ids += text_ids(trailing)
    if terminal:
        ids += control_id(IM_END)
    return ids


def json_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def cases() -> list[tuple[str, list[int]]]:
    rows: list[tuple[str, list[int]]] = []

    def add(name: str, ids: list[int]) -> None:
        rows.append((name, ids))

    add("empty", assistant_ids())
    add("plain_text", assistant_ids("Hello, world!"))
    add("whitespace_only", assistant_ids(" \n\t"))
    add("unicode_multiline_text", assistant_ids("Olá, 世界! 👩‍💻\nSegunda linha."))
    add("literal_tool_markup_is_text", assistant_ids("Literal <tool_call> and </tool_call> text"))
    add("literal_think_markup_is_text", assistant_ids("Literal <think>not a control</think>"))
    add("think_and_text", assistant_ids("A resposta é 4.", reasoning="Preciso somar 2 + 2."))
    add("empty_think_and_text", assistant_ids("Conteúdo", reasoning=""))
    add("think_without_text", assistant_ids(reasoning="Somente raciocínio"))
    add("multiline_unicode_think", assistant_ids("Pronto", reasoning="linha 1\n世界\nlinha 3 ✅"))

    no_params = function_body("ping")
    add("one_call_without_parameters", assistant_ids(calls=[no_params]))
    add(
        "think_and_one_call",
        assistant_ids(reasoning="Vou consultar o clima.", calls=[function_body("get_weather", [("city", json_value("Paris"))])]),
    )
    add("json_string_parameter", assistant_ids(calls=[function_body("echo", [("value", json_value("hello"))])]))
    add("unquoted_string_fallback", assistant_ids(calls=[function_body("get_weather", [("city", "São Paulo")])]))
    add("integer_parameter", assistant_ids(calls=[function_body("set_count", [("count", "42")])]))
    add("negative_float_parameter", assistant_ids(calls=[function_body("set_temperature", [("value", "-12.5")])]))
    add("boolean_parameters", assistant_ids(calls=[function_body("flags", [("enabled", "true"), ("disabled", "false")])]))
    add("null_parameter", assistant_ids(calls=[function_body("set_value", [("value", "null")])]))
    add(
        "escaped_json_string_parameter",
        assistant_ids(calls=[function_body("echo", [("value", json_value("aspas: \"; barra: \\; newline:\n"))])]),
    )
    add(
        "nested_json_object_parameter",
        assistant_ids(calls=[function_body("configure", [("options", json_value({"city": "東京", "days": 3, "units": {"temp": "°C"}, "ok": True}))])]),
    )
    add(
        "json_array_parameter",
        assistant_ids(calls=[function_body("collect", [("items", json_value([1, "two", False, None, {"x": [3, 4]}]))])]),
    )
    add(
        "multiline_json_parameter",
        assistant_ids(calls=[function_body("configure", [("options", '{\n  "city": "Paris",\n  "days": 2\n}')])]),
    )
    add(
        "multiline_string_fallback",
        assistant_ids(calls=[function_body("write_file", [("contents", "first line\nsecond line\n第三行")])]),
    )
    add("empty_parameter_fallback", assistant_ids(calls=[function_body("echo", [("value", "")])]))
    add("whitespace_parameter_fallback", assistant_ids(calls=[function_body("echo", [("value", "  not json  ")])]))
    add("duplicate_parameter_last_wins", assistant_ids(calls=[function_body("set_value", [("value", "1"), ("value", "2")])]))
    add("duplicate_json_object_key_last_wins", assistant_ids(calls=[function_body("configure", [("options", '{"x":1,"x":2}')])]))
    add(
        "multiple_parameters_and_unicode_keys",
        assistant_ids(calls=[function_body("schedule", [("city name", json_value("Lisboa")), ("dia", "2"), ("note", "amanhã cedo")])]),
    )
    add(
        "two_tool_calls",
        assistant_ids(calls=[function_body("get_weather", [("city", json_value("Paris"))]), function_body("get_time", [("tz", json_value("UTC"))])]),
    )
    add(
        "three_tool_calls",
        assistant_ids(calls=[function_body("one", [("x", "1")]), function_body("two", [("x", "2")]), function_body("three", [("x", "3")])]),
    )
    add("content_before_call", assistant_ids("Vou verificar.\n", calls=[function_body("check", [("x", "true")])]))
    between_calls = (
        control_id(TOOL_CALL_O)
        + text_ids(function_body("one"))
        + control_id(TOOL_CALL_C)
        + text_ids("texto intermediário ignorado")
        + control_id(TOOL_CALL_O)
        + text_ids(function_body("two"))
        + control_id(TOOL_CALL_C)
    )
    add("text_between_calls_is_ignored", between_calls)
    add("trailing_text_after_call_is_ignored", assistant_ids(calls=[no_params], trailing="texto final ignorado"))
    add("terminal_after_plain_text", assistant_ids("Done", terminal=True))
    add("terminal_after_think", assistant_ids("Done", reasoning="Reason", terminal=True))
    add("terminal_after_tool_call", assistant_ids(calls=[no_params], terminal=True))
    add("terminal_truncates_trailing_text", assistant_ids("Done", terminal=True) + text_ids("ignored <|im_end|> text"))
    add("terminal_before_call_truncates_call", control_id(IM_END) + assistant_ids(calls=[no_params]))
    add("crlf_tool_call", assistant_ids(calls=[function_body("get_weather", [("city", json_value("Paris"))], newline="\r\n")]))
    add("unicode_and_spaces_in_function_name", assistant_ids(calls=[function_body("get_weather.v2 β", [("city", "Paris")])]))
    add("empty_function_name", assistant_ids(calls=[function_body("")]))
    add("invalid_json_falls_back_to_string", assistant_ids(calls=[function_body("echo", [("value", "{not-json]")])]))

    add("error_missing_tool_close", control_id(TOOL_CALL_O) + text_ids(no_params))
    add("error_missing_think_close", control_id(THINK_O) + text_ids("unfinished reasoning"))
    add(
        "error_invalid_function_markup",
        control_id(TOOL_CALL_O) + text_ids("\n<function>\n</function>\n") + control_id(TOOL_CALL_C),
    )
    add(
        "error_missing_newline_after_tool_open",
        control_id(TOOL_CALL_O) + text_ids(no_params.lstrip("\n")) + control_id(TOOL_CALL_C),
    )
    add(
        "error_wrong_function_close",
        control_id(TOOL_CALL_O) + text_ids("\n<function=ping>\n</functionX>\n") + control_id(TOOL_CALL_C),
    )
    add(
        "error_missing_newline_before_tool_close",
        control_id(TOOL_CALL_O) + text_ids("\n<function=ping>\n</function>") + control_id(TOOL_CALL_C),
    )
    add("error_tool_close_missing_before_terminal", control_id(TOOL_CALL_O) + text_ids(no_params) + control_id(IM_END))
    add(
        "error_nested_tool_open",
        control_id(TOOL_CALL_O) + control_id(TOOL_CALL_O) + text_ids(no_params) + control_id(TOOL_CALL_C),
    )
    add("error_empty_tool_body", control_id(TOOL_CALL_O) + control_id(TOOL_CALL_C))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    reference = load_reference(args.pack.expanduser())
    tokenizer = FixtureTokenizer()
    goldens: list[dict[str, Any]] = []
    error_count = 0
    for name, ids in cases():
        row: dict[str, Any] = {"case": name, "ids": ids}
        try:
            row["expected"] = reference.parse_assistant_response_ids(ids, tokenizer)
        except ValueError as error:
            row["error"] = str(error)
            error_count += 1
        goldens.append(row)

    if len(goldens) < 30:
        raise RuntimeError("tool-call golden corpus must contain at least 30 cases")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(goldens, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(goldens)} cases; {error_count} expected errors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
