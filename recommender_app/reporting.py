from __future__ import annotations

from datetime import datetime
from pathlib import Path


def generate_report(
    report_path: str,
    app_version: str,
    purchases_count: int,
    users_count: int,
    items_count: int,
    precision: float,
    recall: float,
    recommendations: list[tuple[str, float]],
    chart_path: str,
) -> None:
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "Recommendation App Report",
        "========================",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"App version: {app_version}",
        "",
        "Dataset summary:",
        f"- Purchases: {purchases_count}",
        f"- Users: {users_count}",
        f"- Items: {items_count}",
        "",
        "Quality metrics:",
        f"- Precision@K: {precision:.3f}",
        f"- Recall@K: {recall:.3f}",
        "",
        "Recommendations:",
    ]

    if recommendations:
        for item_id, score in recommendations:
            lines.append(f"- {item_id}: {score:.3f}")
    else:
        lines.append("- No recommendations available")

    lines.extend(["", f"Accuracy chart: {chart_path}"])

    path.write_text("\n".join(lines), encoding="utf-8")
