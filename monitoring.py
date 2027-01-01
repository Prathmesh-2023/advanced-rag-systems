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


class MetricsCollector:
    def __init__(self):
        self.requests_total = 0
        self.errors_total = 0
        self.latency_sum = 0
        self.latency_count = 0
        self.tokens_input = 0
        self.tokens_output = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def record_request(
        self, latency_ms, input_tokens, output_tokens, error=False, cache_hit=False
    ):
        self.requests_total += 1
        self.errors_total += 1 if error else 0

        self.latency_sum += latency_ms
        self.latency_count += 1

        self.tokens_input += input_tokens
        self.tokens_output += output_tokens

        self.cache_hits += 1 if cache_hit else 0
        self.cache_misses += 0 if cache_hit else 1

    def get_summary(self):

        if self.requests_total == 0:
            error_rate = 0
        else:
            error_rate = (self.errors_total / self.requests_total) * 100

        if self.latency_count == 0:
            avg_latency = 0
        else:
            avg_latency = (self.latency_sum * 0.01) / self.latency_count

        total_cache_req = self.cache_misses + self.cache_hits
        if total_cache_req == 0:
            cache_hit_rate = 0
        else:
            cache_hit_rate = (self.cache_hits / total_cache_req) * 100

        return {
            "total_requests": self.requests_total,
            "total_errors": self.errors_total,
            "error_rate": error_rate,
            "avg_latency_ms": avg_latency,
            "total_input_tokens": self.tokens_input,
            "total_output_tokens": self.tokens_output,
            "cache_hit_rate": cache_hit_rate,
        }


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
