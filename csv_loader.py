"""Load FDA AI/ML-enabled devices from the official CSV export."""

import csv
from pathlib import Path
from typing import Optional

import config
from models import Device


def load_devices(
    csv_path: str | Path,
    limit: Optional[int] = None,
    offset: int = 0,
) -> list[Device]:
    """
    Parse the FDA AI/ML-enabled devices CSV into Device objects.

    Args:
        csv_path: Path to the CSV file.
        limit: Maximum number of devices to return (after offset).
        offset: Number of rows to skip from the start (for batching).

    Returns:
        List of Device objects.
    """
    devices: list[Device] = []
    csv_path = Path(csv_path)

    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row_idx, row in enumerate(reader):
            if row_idx < offset:
                continue
            if limit is not None and len(devices) >= limit:
                break

            submission = row.get(config.CSV_SUBMISSION_NUMBER, "").strip()
            device_name = row.get(config.CSV_DEVICE_NAME, "").strip()

            # Skip blank rows
            if not submission or not device_name:
                continue

            devices.append(
                Device(
                    submission_number=submission,
                    device_name=device_name,
                    company=row.get(config.CSV_COMPANY, "").strip(),
                    decision_date=row.get(config.CSV_DECISION_DATE, "").strip(),
                    panel=row.get(config.CSV_PANEL, "").strip(),
                    product_code=row.get(config.CSV_PRODUCT_CODE, "").strip(),
                )
            )

    return devices
