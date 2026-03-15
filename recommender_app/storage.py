from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(slots=True)
class PurchaseRecord:
    user_id: str
    item_id: str
    quantity: float


def save_purchases(file_path: str | Path, purchases: Iterable[PurchaseRecord]) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["user_id", "item_id", "quantity"])
        for row in purchases:
            writer.writerow([row.user_id, row.item_id, row.quantity])


def load_purchases(file_path: str | Path, logger) -> list[PurchaseRecord]:
    path = Path(file_path)
    if not path.exists():
        return []

    rows: list[PurchaseRecord] = []
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for index, raw in enumerate(reader, start=2):
            user_id = str(raw.get("user_id", "")).strip()
            item_id = str(raw.get("item_id", "")).strip()
            quantity_raw = str(raw.get("quantity", "")).strip()

            if not user_id or not item_id:
                logger.warning("Skipped line %s because user_id/item_id is empty", index)
                continue

            try:
                quantity = float(quantity_raw)
            except ValueError:
                logger.warning("Skipped line %s because quantity is invalid: %s", index, quantity_raw)
                continue

            if quantity <= 0:
                logger.warning("Skipped line %s because quantity <= 0", index)
                continue

            rows.append(PurchaseRecord(user_id=user_id, item_id=item_id, quantity=quantity))

    return rows
