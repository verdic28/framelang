"""Built-in model adapters; optional dependencies are lazy-loaded."""
from .base import GenerationRequest, GenerationResponse, ModelAdapter
from .callable import CallableAdapter
from .openai_compatible import OpenAICompatibleAdapter
from .ollama import OllamaAdapter
from .gemini import GeminiAdapter
from .transformers import TransformersAdapter
from .soft_budget import SoftThinkBudget

__all__ = ["GenerationRequest", "GenerationResponse", "ModelAdapter", "CallableAdapter", "OpenAICompatibleAdapter", "OllamaAdapter", "GeminiAdapter", "TransformersAdapter", "SoftThinkBudget"]
