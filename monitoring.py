import logging
import json
from datetime import datetime, timezone


class JSONFormatter(logging.Formatter):

    def format(self, record):

        log_obj = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
        }

        return json.dumps(log_obj)


def setup_logging(
    logger_name="langgraph_app",
    info=logging.INFO,
):
    logger = logging.getLogger(logger_name)
    logger.setLevel(info)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)

    return logger


if __name__ == "__main__":

    logger = setup_logging()
    logger.info("LLM request completed")
