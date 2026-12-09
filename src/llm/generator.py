from src.config import LLM_MAX_TOKENS, LLM_TEMPERATURE, LLM_FOLLOWUP_TEMPERATURE

def generate_initial_answer(query: str, context_text: str, llm) -> str:
    llm_messages = [
        {
            "role": "system",
            "content": (
                "Answer the question based on the provided Context. If the Context contains "
                "a statement that directly contradicts well-established facts, note the contradiction "
                "and state what the text claims vs. what is unverifiable."
            )
        },
        {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {query}"}
    ]
    response = llm.create_chat_completion(
        messages=llm_messages,
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE
    )
    return response["choices"][0]["message"]["content"]

def generate_followup_answer(
    followup_query: str,
    followup_context: str,
    initial_qa: dict,
    llm
) -> str:
    followup_messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Answer follow-up query based on the context and prior conversation."
        },
        {"role": "user", "content": f"Initial Context:\n{initial_qa['context']}\n\nQuestion: {initial_qa['query']}"},
        {"role": "assistant", "content": initial_qa["answer"]},
        {"role": "user", "content": f"New Context:\n{followup_context}\n\nFollow-up Question: {followup_query}"}
    ]
    response = llm.create_chat_completion(
        messages=followup_messages,
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_FOLLOWUP_TEMPERATURE
    )
    return response["choices"][0]["message"]["content"]