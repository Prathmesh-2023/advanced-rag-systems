from langsmith import Client
from dotenv import load_dotenv
import os

load_dotenv(override=True)

client = Client(
    api_key=os.getenv("LANGSMITH_API_KEY"), api_url=os.getenv("LANGSMITH_ENDPOINT")
)

try:
    projects = list(client.list_projects(limit=5))
    print("Authentication successful!")

    for project in projects:
        print(project.name)

except Exception as e:
    print("Authentication failed:", repr(e))
