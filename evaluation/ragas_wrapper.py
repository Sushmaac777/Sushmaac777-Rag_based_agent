from typing import Any, List, Optional
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from config import settings
import requests
import os

class RagasGroqLLM(BaseChatModel):
    """
    A custom LangChain wrapper for Groq to be used as a Judge in RAGAS.
    """
    model_name: str = "llama-3.3-70b-versatile"
    groq_api_key: str = settings.GROQ_API_KEY

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        
        prompt = messages[-1].content
        
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0
        }
        
        try:
            response = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=data)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
        except Exception as e:
            print(f"Groq Error: {e}")
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Error generating response."))])

    @property
    def _llm_type(self) -> str:
        return "groq-custom"

class RagasEmbeddings:
    """
    Wrapper for our local Embedder to be compatible with Ragas/LangChain.
    """
    def __init__(self):
        from embedding.embedder import Embedder
        self.embedder = Embedder()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embedder.get_embedding(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self.embedder.get_embedding(text)
