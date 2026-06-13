from dotenv import load_dotenv
from openai import OpenAI
import json
import sys

from ingest import load_faq_data, build_index

load_dotenv()
openai_client = OpenAI()

documents = load_faq_data()
index = build_index(documents)

# messages = [
#     {"role": "user", "content": "How does the agentic loop keep calling the model until it stops?"}
# ]

search_tool = {
    "type": "function",
    "name": "search",
    "description": "Search the database for entries matching the given query.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query text to look up in the content and filename"
            }
        },
        "required": ["query"],
        "additionalProperties": False
    }
}

def search(query):
    boost_dict = {"content": 3.0}
    filter_dict = {}

    return index.search(
        query,
        num_results=5,
        boost_dict=boost_dict,
        filter_dict=filter_dict
    )

def make_call(call):
    args = json.loads(call.arguments)

    if call.name == "search":
        result = search(**args)

    result_json = json.dumps(result, indent=2)

    return {
        "type": "function_call_output",
        "call_id": call.call_id,
        "output": result_json,
    }

def agent_loop(instructions, question, model="gpt-5.4-mini") -> str:
    messages = [
        {"role": "developer", "content": instructions},
        {"role": "user", "content": question}
    ]

    it = 1

    while True:
        print(f"iteration #{it}...")
        has_function_calls = False

        response = openai_client.responses.create(
            model=model,
            input=messages,
            tools=[search_tool]
        )

        messages.extend(response.output)

        for item in response.output:
            if item.type == "function_call":
                print("function_call:", item.name, item.arguments)
                call_output = make_call(item)
                messages.append(call_output)
                has_function_calls = True

            elif item.type == "message":
                print("ASSISTANT:")
                last_answer = item.content[0].text
                print(item.content[0].text)

        it = it + 1
        if has_function_calls == False:
            break

    return last_answer

# instructions = """
# You're a course teaching assistant.
# Answer the QUESTION based on the CONTEXT from the FAQ database.
# Use only the facts from the CONTEXT when answering the QUESTION.
# """.strip()

# agent_loop(instructions, "How do I run Olama locally?")
# agent_loop(instructions, "I just discovered the course. Can I still join it?")

# instructions = """
# You're a course teaching assistant.
# You're given a question from a course student and your task is to answer it.

# If you want to look up information, use the search function. 
# Use as many keywords from the user question as possible when making first requests.

# Make multiple searches. First perform search, analyze the results 
# and then perform more searches. 

# At the end, ask if there are other areas that the user wants to explore.
# """.strip()

# agent_loop(instructions, "I just discovered the course. Can I join it?")

# agent_loop(instructions, "what's queen gambit?")

instructions = """
You're a course teaching assistant.
You're given a question from a course student and your task is to answer it.

If you want to look up information, use the search function. 
filename should be considered as lesson page.

Make multiple searches. First perform search, analyze the results 
and then perform more searches. 

The question has to be about the course or its logistics, offtopic questions 
shouldn't be answered, don't do it yourself. Only use the 
facts from the database.

At the end, ask if there are other areas that the user wants to explore.
""".strip()
instructions = """You're a course teaching assistant. Answer the student's question using the search tool. Make multiple searches with different keywords before answering."""
print(sys.argv[1])
agent_loop(instructions, sys.argv[1])