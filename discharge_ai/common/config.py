"""
discharge_ai/common/config.py
=============================

One place for every path, port and YAML/JSON config file used by the system.
Every other module imports from here, so nothing else has to hard-code a path.
"""

import json
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Project root = the folder that holds Data/, configs/, mock_ehr/, discharge_ai/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Read the .env file once, for every process that imports this module
load_dotenv(PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
CONFIG_DIR = PROJECT_ROOT / "configs"
INPUT_ROOT = PROJECT_ROOT / "Data" / "incoming"      # MCP Roots workspace
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
REPORTS_DIR = DATA_DIR / "reports"
SESSIONS_DIR = DATA_DIR / "sessions"
OUTPUT_DIR = DATA_DIR / "output"

for _folder in (DATA_DIR, VECTOR_DB_DIR, REPORTS_DIR, SESSIONS_DIR, OUTPUT_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

# The three document folders inside Data/incoming (spec: rules.yaml ingestion)
DOC_TYPE_FOLDERS = {
    "doctor_report": INPUT_ROOT / "doctor_reports",
    "lab_report": INPUT_ROOT / "lab_reports",
    "bill": INPUT_ROOT / "bills",
}

# ---------------------------------------------------------------------------
# Ports (spec Table 14 - System Port Map)
# ---------------------------------------------------------------------------
PORT_MOCK_EHR = 8050
PORT_MCP_PRIMARY = 8200
PORT_MCP_SECONDARY = 8201
PORT_EXTRACTOR = 8100
PORT_VALIDATOR = 8101
PORT_NORMALIZER = 8102
PORT_MONITOR = 8103
PORT_SUMMARY = 8104
PORT_RAG_QA = 8105
PORT_HOST = 8083
PORT_DASHBOARD = 8501

HOST_IP = "127.0.0.1"

MCP_PRIMARY_URL = f"http://{HOST_IP}:{PORT_MCP_PRIMARY}/clinicaltools"
MCP_SECONDARY_URL = f"http://{HOST_IP}:{PORT_MCP_SECONDARY}/analyticstools"
MOCK_EHR_URL = f"http://{HOST_IP}:{PORT_MOCK_EHR}"

# ---------------------------------------------------------------------------
# A2A shared-secret auth (spec section 5)
# ---------------------------------------------------------------------------
A2A_AUTH_HEADER = "X-Agent-Auth-Token"
A2A_AUTH_TOKEN = os.getenv("A2A_AUTH_TOKEN", "st-marian-shared-secret")


# ---------------------------------------------------------------------------
# Small file helpers (same style as the course reference code)
# ---------------------------------------------------------------------------
def read_json_as_dict(filename: str | Path) -> dict:
    """Reads a JSON file and returns its content as a Python dictionary."""
    try:
        with open(filename, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found.")
        return {}
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from the file '{filename}'.")
        return {}


def read_yaml_as_dict(filename: str | Path) -> dict:
    """Reads a YAML file and returns its content as a Python dictionary."""
    try:
        with open(filename, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)
    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found.")
        return {}
    except yaml.YAMLError as error:
        print(f"Error: Could not parse YAML from '{filename}': {error}")
        return {}


# ---------------------------------------------------------------------------
# The four config files
# ---------------------------------------------------------------------------
def load_rules() -> dict:
    """configs/rules.yaml - completeness, reconciliation and risk rules."""
    return read_yaml_as_dict(CONFIG_DIR / "rules.yaml")


def load_prompts() -> dict:
    """configs/prompts.yaml - the 5 MCP Prompt templates."""
    return read_yaml_as_dict(CONFIG_DIR / "prompts.yaml")


def load_agent_config() -> dict:
    """configs/agent_config.yaml - agent / framework / port wiring."""
    return read_yaml_as_dict(CONFIG_DIR / "agent_config.yaml")


def load_mcp_servers() -> dict:
    """configs/mcpservers.json - MultiServerMCPClient configuration."""
    return read_json_as_dict(CONFIG_DIR / "mcpservers.json")


def load_a2a_servers() -> dict:
    """configs/a2a_servers.json - remote A2A agent addresses for the host."""
    return read_json_as_dict(CONFIG_DIR / "a2a_servers.json")


if __name__ == "__main__":
    from rich import print as cprint

    cprint("[cyan1]PROJECT_ROOT:[/cyan1]", str(PROJECT_ROOT))
    cprint("[cyan1]INPUT_ROOT  :[/cyan1]", str(INPUT_ROOT))
    cprint("[cyan1]MCP servers :[/cyan1]", load_mcp_servers())
    cprint("[cyan1]A2A servers :[/cyan1]", load_a2a_servers())
    cprint("[cyan1]Rules keys  :[/cyan1]", list(load_rules().keys()))
    cprint("[cyan1]Prompt names:[/cyan1]", list(load_prompts().keys()))
