from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class AppConfig:
    app_name: str
    version: str
    theme_bg: str
    theme_accent: str
    default_data_file: str
    default_report_file: str
    log_file: str


DEFAULT_CONFIG = AppConfig(
    app_name="Shop Recommender",
    version="1.0.0",
    theme_bg="#f8f7f2",
    theme_accent="#2f6f4f",
    default_data_file="../data/purchases.csv",
    default_report_file="../output/report.txt",
    log_file="../output/app.log",
)


def load_config(config_path: str | Path) -> AppConfig:
    path = Path(config_path)
    if not path.exists():
        return DEFAULT_CONFIG

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return AppConfig(
        app_name=str(data.get("app_name", DEFAULT_CONFIG.app_name)),
        version=str(data.get("version", DEFAULT_CONFIG.version)),
        theme_bg=str(data.get("theme", {}).get("bg", DEFAULT_CONFIG.theme_bg)),
        theme_accent=str(data.get("theme", {}).get("accent", DEFAULT_CONFIG.theme_accent)),
        default_data_file=str(data.get("paths", {}).get("default_data_file", DEFAULT_CONFIG.default_data_file)),
        default_report_file=str(data.get("paths", {}).get("default_report_file", DEFAULT_CONFIG.default_report_file)),
        log_file=str(data.get("paths", {}).get("log_file", DEFAULT_CONFIG.log_file)),
    )
