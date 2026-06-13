from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
openai_client = OpenAI()

from rag_helper import RAGBase
from ingest import load_faq_data, build_index

documents = load_faq_data()
index = build_index(documents)

instructions = """
You're a course teaching assistant.
Answer the QUESTION based on the content from the database.
Use only the facts from the content when answering the QUESTION.
""".strip()

assistant = RAGBase(
    index=index,
    llm_client=openai_client,
    instructions=instructions,
)

result = assistant.rag("How does the agentic loop keep calling the model until it stops?")
print(result)