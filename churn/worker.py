"""Scheduler + batch worker:   python -m churn.worker"""
import logging
import time
from datetime import datetime, timezone

from churn.batch import create_job, run_next
from churn.config import settings
from churn.db import migrate
from churn.registry import NoModel, production_row


def schedule(now: datetime) -> None:
    """One job per day. The date in request_id makes calling this repeatedly harmless."""
    if 0 <= settings.daily_batch_hour <= now.hour:
        try:
            production_row()
        except NoModel:
            return  # nothing to score with yet: try again later
        create_job(f"daily-{now.date().isoformat()}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    migrate()
    logging.getLogger("churn.worker").info("worker ready")
    while True:
        try:
            schedule(datetime.now(timezone.utc))
            if run_next():
                continue
        except Exception:
            logging.getLogger("churn.worker").exception("worker error")
        time.sleep(5)


if __name__ == "__main__":
    main()