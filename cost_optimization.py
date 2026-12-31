import hashlib
from typing import Optional
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()


class SemanticCache:
    def __init__(self, similarity_threshold=0.9) -> None:
        self.similarity_threshold = similarity_threshold
        self.cache: dict[str, dict[str, str]] = {}

    def _hash_query(self, query: str) -> str:
        query = query.lower().strip()

        byte_code = query.encode()
        encoded_string = hashlib.md5(byte_code)

        return encoded_string.hexdigest()

    def set(self, query: str, response: str) -> None:
        query_hash = self._hash_query(query)
        self.cache[query_hash] = {"query": query, "response": response}

    def get(self, query: str) -> Optional[str]:
        query_hash = self._hash_query(query)

        if query_hash in self.cache:
            return self.cache[query_hash]["response"]

        return None

    def stats(self) -> dict:
        return {"cached_queries": len(self.cache)}


class CachedLLM:

    def __init__(self):
        self.llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
        self.cache = SemanticCache()
        self.cache_hits = 0
        self.cache_misses = 0

    def invoke(self, query: str) -> tuple[str, bool]:

        cached_res = self.cache.get(query)

        if cached_res is not None:
            self.cache_hits += 1
            return (cached_res, True)

        self.cache_misses += 1
        response = self.llm.invoke(query)
        llm_response = response.text

        self.cache.set(query, llm_response)

        return (llm_response, False)

    def get_stats(self) -> dict:
        total_req = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_req) if total_req != 0 else 0

        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": f"{hit_rate:.1%}",
        }


if __name__ == "__main__":
    obj = SemanticCache()

    obj.set("What is Python?", "Python is a programming language.")

    print(obj.get("What is Python?"))
    print(obj.get("what is python?"))
    print(obj.get("What is Java?"))
    print(obj.stats())
