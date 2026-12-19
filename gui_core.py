"""Local-only subprocess adapter for finance portfolio dashboards.

The reviewed configuration, not untrusted user input, determines which Python
entrypoints can execute. No shell is invoked; no network sharing is enabled.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "gui_config.json"
_TICKER_PATTERN = re.compile(r"^[A-Za-z0-9^._=-]{1,14}$")
_PARAM_PATTERN = re.compile(r"^\{param:([a-z][a-z0-9_]*)\}$")
_MAX_OUTPUT_ROWS = 500


def load_config(path: Path = CONFIG_PATH) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config.get("commands"), list) or not config["commands"]:
        raise ValueError("Config must contain at least one command")
    for args in config["commands"]:
        if not isinstance(args, list) or not args or args[0] != "{python}":
            raise ValueError("Every configured command must start with {python}")
        if len(args) < 2 or (args[1] == "-m" and len(args) < 3) or (args[1] != "-m" and not args[1].endswith(".py")):
            raise ValueError("Commands must use an explicit Python module or script")
        if not all(isinstance(arg, str) for arg in args):
            raise ValueError("Every command argument must be a string")
    for spec in config.get("parameters", []):
        if spec.get("type") == "date" and spec.get("default") == "@tomorrow":
            spec["default"] = (date.today() + timedelta(days=1)).isoformat()
    names = [p.get("name") for p in config.get("parameters", [])]
    if len(names) != len(set(names)) or any(not re.fullmatch(r"[a-z][a-z0-9_]*", n or "") for n in names):
        raise ValueError("Parameter names must be distinct and safe")
    return config


def checked_path(root: Path, relative: str) -> Path:
    """Prevent a local dashboard from opening paths beyond the project tree."""
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path outside project: {relative}")
    return target


def normalize_date(value: str) -> str:
    return date.fromisoformat(str(value).strip()).isoformat()


def normalize_parameters(config: dict, params: dict | None = None) -> dict[str, str]:
    params = {} if params is None else dict(params)
    spec_names = {spec["name"] for spec in config.get("parameters", [])}
    if set(params) - spec_names:
        raise ValueError("Unknown dashboard parameter: " + ", ".join(sorted(set(params)-spec_names)))
    validated = {}
    for spec in config.get("parameters", []):
        name, kind = spec["name"], spec["type"]
        value = params.get(name, spec.get("default"))
        if value is None or str(value).strip() == "":
            raise ValueError(f"{name} is required")
        if kind == "ticker":
            s = str(value).strip().upper()
            if not _TICKER_PATTERN.fullmatch(s):
                raise ValueError(f"{name} must be a valid ticker symbol")
        elif kind == "ticker_list":
            tickers = [x.strip().upper() for x in str(value).split(",") if x.strip()]
            if not (2 <= len(tickers) <= 25) or len(tickers) != len(set(tickers)) or not all(_TICKER_PATTERN.fullmatch(x) for x in tickers):
                raise ValueError(f"{name} must contain 2–25 unique comma-separated ticker symbols")
            s = ",".join(tickers)
        elif kind == "date":
            s = normalize_date(str(value))
        elif kind in ("integer", "float"):
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be numeric") from exc
            if not math.isfinite(number):
                raise ValueError(f"{name} must be finite")
            if kind == "integer":
                if number != int(number):
                    raise ValueError(f"{name} must be a whole number")
                s = str(int(number))
            else:
                s = format(number, "g")
            if "min" in spec and number < float(spec["min"]):
                raise ValueError(f"{name} must be at least {spec['min']}")
            if "max" in spec and number > float(spec["max"]):
                raise ValueError(f"{name} must be at most {spec['max']}")
        else:
            raise ValueError(f"Unsupported parameter type: {kind}")
        validated[name] = s
    if "start" in validated and "end" in validated and validated["start"] >= validated["end"]:
        raise ValueError("Start date must be earlier than end date (exclusive)")
    if validated.get("ticker1") and validated.get("ticker2") and validated["ticker1"] == validated["ticker2"]:
        raise ValueError("Pair symbols must be different")
    return validated


def compile_commands(config: dict, date_value: str = "", params: dict | None = None) -> list[list[str]]:
    validated = normalize_parameters(config, params)
    if config.get("date"):
        date_value = normalize_date(date_value or config["date"])
    compiled = []
    for command in config["commands"]:
        args = []
        for arg in command:
            if arg == "{python}":
                args.append(sys.executable)
            elif arg == "{date}":
                args.append(date_value)
            elif (match := _PARAM_PATTERN.fullmatch(arg)):
                if match[1] not in validated:
                    raise ValueError(f"No declared dashboard parameter for {match[1]}")
                args.append(validated[match[1]])
            else:
                args.append(arg)
        compiled.append(args)
    return compiled


def csv_table(path: Path):
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        records = list(reader)
    return {"headers": reader.fieldnames or [],
            "data": [[row.get(col, "") for col in (reader.fieldnames or [])] for row in records[-_MAX_OUTPUT_ROWS:]]}


def json_table(path: Path, kind: str):
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if kind == "primary":
        funds = data.get("funds", {})
        keys = ["nav_pln", "nav_per_unit_pln", "management_fee_accrual_pln", "exception_count", "review_status"]
        return {"headers": ["Fund", "Draft NAV (PLN)", "NAV / unit", "Fee accrual", "Open items", "Review status"],
                "data": [[fid]+[details.get(key, "") for key in keys] for fid, details in funds.items()]}
    issues = data.get("exceptions", [])
    keys = ("fund", "type", "reference", "difference", "status", "explanation")
    return {"headers": ["Fund", "Type", "Reference", "Difference", "Status", "Follow-up"],
            "data": [[row.get(key, "") for key in keys] for row in issues]}


def read_table(root: Path, config: dict, key: str):
    rel = config.get(key)
    if not rel:
        return None
    path = checked_path(root, rel)
    return json_table(path, key) if path.suffix.lower() == ".json" else csv_table(path)


def artifacts(root: Path, config: dict):
    images, available = [], []
    for rel in config.get("images", []):
        path = checked_path(root, rel)
        if path.is_file():
            images.append((str(path), path.name.replace("_", " ").removesuffix(".png")))
    for rel in config.get("files", []):
        path = checked_path(root, rel)
        if path.is_file():
            available.append(str(path))
    note = ""
    if config.get("markdown"):
        path = checked_path(root, config["markdown"])
        if path.is_file():
            note = path.read_text(encoding="utf-8")[:22000]
    if config.get("static_notice"):
        note += "\n\n> **Static/reference files:** " + config["static_notice"]
    return images, available, note


def run_analysis(config: dict, date_value: str = "", root: Path = ROOT, params: dict | None = None):
    """Run reviewed engine commands. Seven values match the GUI outputs."""
    root = Path(root).resolve()
    logs = []
    try:
        commands = compile_commands(config, date_value, params)
        for command in commands:
            if command[1] == "-m":
                if len(command) < 3 or not re.fullmatch(r"[a-zA-Z_]\w*(\.[a-zA-Z_]\w*)*", command[2]):
                    raise ValueError("Invalid configured module name")
            elif command[1].endswith(".py"):
                script = checked_path(root, command[1])
                if not script.is_file():
                    raise FileNotFoundError(f"Engine not found: {command[1]}")
            else:
                raise ValueError("Unsupported configured entrypoint")
            environment = dict(os.environ)
            environment.update({str(k): str(v) for k,v in config.get("env", {}).items()})
            environment["PYTHONUNBUFFERED"] = "1"
            started = time.monotonic()
            process = subprocess.run(command, cwd=root, env=environment,
                                     text=True, encoding="utf-8", errors="replace",
                                     capture_output=True, timeout=config.get("timeout", 180), check=False)
            seconds = time.monotonic() - started
            logs.append(f"$ {' '.join(command[1:])} | {seconds:.1f} seconds | exit {process.returncode}\n")
            logs.append(process.stdout[-20000:])
            if process.stderr:
                logs.append("\n--- STDERR ---\n" + process.stderr[-10000:])
            if process.returncode:
                return ("❌ **Engine execution failed.** Check the console output.",
                        "\n".join(logs), None, None, [], [], "")
        images, downloads, report = artifacts(root, config)
        note = config.get("static_notice", "")
        status = "✅ **Engine completed successfully.** Available artifacts are listed below; some may be original reference files."
        if note: status += " Static example deliverables are not regenerated by this command."
        return (status,"\n".join(logs),read_table(root,config,"primary"),
                read_table(root,config,"secondary"),images,downloads,report)
    except (ValueError, KeyError, TypeError, FileNotFoundError, subprocess.TimeoutExpired,
            OSError, json.JSONDecodeError) as exc:
        return (f"❌ **Run failed:** {type(exc).__name__}: {exc}",
                "\n".join(logs), None, None, [], [], "")
