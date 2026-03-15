from __future__ import annotations

from recommender_app.config import load_config
from recommender_app.gui import RecommenderApp
from recommender_app.logger_setup import setup_logging


def main() -> None:
    config = load_config("config.json")
    logger = setup_logging(config.log_file)
    logger.info("Application started")

    app = RecommenderApp(config=config, logger=logger)
    app.mainloop()

    logger.info("Application closed")


if __name__ == "__main__":
    main()
