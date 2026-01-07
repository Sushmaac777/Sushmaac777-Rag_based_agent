import requests
from config import settings

class ReasoningEngine:
    """
    The reasoning step: Context + Question -> Answer.
    Supports free providers like Groq and local ones like Ollama.
    """
    
    def __init__(self):
        self.provider = settings.LLM_PROVIDER
        self.model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile" if self.provider == "groq" else "llama3")

    def construct_prompt(self, query, context_chunks, history=None):
        # Format context with source information
        formatted_chunks = [f"{chunk['content']}\n(Source: {chunk['source']})" for chunk in context_chunks]
        context_text = "\n---\n".join(formatted_chunks)
        
        history_text = ""
        if history:
            history_text = "\nRECENT CONVERSATION:\n" + "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history])
        
        prompt = f"""
You are a research assistant.

Answer the user’s question using ONLY the provided context and the conversation history.
Do NOT use general knowledge or assumptions.

If the question is broad or ambiguous, do not infer intent.
If the retrieved context does not explicitly answer the question, say:
"I don't know the answer based on the provided documents."

When answering:
- Prefer findings, observations, and results over aims or background.
- Do not generalize beyond what is stated in the context.

Always cite your answer using the format:
[Source: filename].

{history_text}

CONTEXT:
{context_text}

USER QUESTION:
{query}

ANSWER:
"""
        return prompt

    def generate_answer(self, query, context_chunks, history=None):
        if self.provider == "mock":
            return f"[Simulated Answer based on {len(context_chunks)} chunks]\nTo answer '{query}', I found relevant information in the HR policy documents."

        prompt = self.construct_prompt(query, context_chunks, history)

        response = ""
        if self.provider == "groq":
            response = self._call_groq(prompt)
        elif self.provider == "ollama":
            response = self._call_ollama(prompt)
        else:
            return "Unknown LLM provider configured."

        # Guardrail: Check for hallucinated numbers
        if self._check_hallucinated_numbers(response, context_chunks):
            return "I don't know the answer based on the provided documents. The generated response contained specific numbers or dates not found in the source text."

        return response

    def _check_hallucinated_numbers(self, answer, context_chunks):
        """
        Returns True if the answer contains numbers/dates not present in ANY of the source chunks.
        Strictness: If answer has digits/months/years/%, and NO chunk has them, we flag it.
        """
        import re
        
        # Regex to find potential numerical facts in answer
        # \d = any digit
        # months|years|% = specific keywords often associated with facts
        trigger_pattern = r"(\d|months|years|%)"
        
        # If answer has simply no numbers, we're safe (or at least skipping this check)
        if not re.search(trigger_pattern, answer, re.IGNORECASE):
            return False
            
        # If answer HAS numbers, we check if ANY chunk also has numbers.
        # This is a loose check (existence vs existence) as requested.
        # "AND no retrieved chunk contains digits"
        
        # We only check for digits in the source to be safe, roughly matching "no retrieved chunk contains digits"
        chunk_digit_pattern = r"\d"
        
        # Check if ANY chunk has a digit
        has_source_digits = False
        for chunk in context_chunks:
            # chunk is a dict, usually {'content': '...'}
            content = chunk.get('content', '')
            if re.search(chunk_digit_pattern, content):
                has_source_digits = True
                break
        
        # If Answer has triggers AND Source has NO digits -> Hallucination likely
        if not has_source_digits:
            print("GUARDRAIL TRIGGERED: Answer has numbers/dates, but Source has no digits.")
            return True
            
        return False

    def contextualize_query(self, query, history):
        """
        Rewrites a user's latest query to be self-contained, based on chat history.
        E.g., "tell me more about him" -> "tell me more about John Doe"
        """
        if not history or self.provider == "mock":
            return query
            
        history_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history[-5:]])
        
        prompt = f"""
You are an expert at reformulating search queries for RAG systems.
Given a conversation history and a new user question, rewrite the question to be standalone and explicit.
Replace pronouns (he, she, it, that) with specific entities from the history.
Do NOT answer the question. Just rewrite it for search.

HISTORY:
{history_text}

USER QUESTION:
{query}

REWRITTEN QUESTION:
"""
        response = ""
        if self.provider == "groq":
            response = self._call_groq(prompt)
        elif self.provider == "ollama":
            response = self._call_ollama(prompt)
            
        cleaned = response.strip().replace('"', '')
        print(f"DEBUG: Contextualized '{query}' -> '{cleaned}'")
        return cleaned

    def expand_query(self, query):
        """
        Generates 3 variations of the user's query to improve retrieval.
        """
        if self.provider == "mock":
            return [query, query + " details", query + " policy"]

        prompt = f"""
You are an expert at refining search queries for RAG systems.
Generate 3 distinct versions of the following user query to retrieve more relevant documents.
Focus on synonyms, formal terms, and related concepts.
Output ONLY the 3 queries, separated by newlines. Do not number them or add text.

User Query: {query}
"""
        response = ""
        if self.provider == "groq":
            response = self._call_groq(prompt)
        elif self.provider == "ollama":
            response = self._call_ollama(prompt)
        
        # Parse response into a list
        queries = [q.strip() for q in response.split('\n') if q.strip()]
        return queries[:3] # Ensure at most 3

    def _call_groq(self, prompt):
        if not settings.GROQ_API_KEY or "your_free_groq_key" in settings.GROQ_API_KEY:
            return "❌ Error: GROQ_API_KEY is not set in .env. Please get a free key from https://console.groq.com/"

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0
        }
        
        # Retry logic for 429 Rate Limits
        import time
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = requests.post(url, headers=headers, json=data)
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429:
                    wait_time = 2 * (attempt + 1)
                    # Silently wait and retry
                    time.sleep(wait_time)
                    continue
                return f"❌ Groq API Error: {e}"
            except Exception as e:
                return f"❌ Groq API Error: {e}"
        
        return "❌ Error: Groq Rate Limit exceeded after retries."

    def _call_ollama(self, prompt):
        data = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }
        try:
            response = requests.post(settings.OLLAMA_BASE_URL, json=data)
            response.raise_for_status()
            return response.json()["response"]
        except Exception as e:
            return f"❌ Ollama Error: {e}. Is Ollama running locally?"

import os
