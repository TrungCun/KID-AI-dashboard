import os
import dspy
from typing import Optional, List, Any
from app.config import OPENAI_API_KEY, MODEL, TEMPERATURE, MAX_TOKENS

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

dspy.configure(
    lm=dspy.LM(
      model=MODEL,
      temperature=TEMPERATURE,
      max_tokens=MAX_TOKENS,
      stop=None,
      cache=False
    )
)

class ReActSignature(dspy.Signature):
  user_request: Optional[str] = dspy.InputField(default = "")
  sql_query: Optional[str] = dspy.OutputField()
  table: Optional[str] = dspy.OutputField()
  reasoning: str = dspy.OutputField()
  answer: str = dspy.OutputField()

class ReActAgent(dspy.Module):
  def __init__(self, prompt: str = None, signature_cls: dspy.Signature = None, tools: List[dspy.Tool] = None):
    tools = tools or []
    self.tools = self._normalize_tools(tools)
    self.base_signature_cls = signature_cls
    self.signature_cls = self._create_signature_with_doc(signature_cls, prompt)

    self.reAct = dspy.ReAct(
      signature=self.signature_cls,
      tools=self.tools,
      max_iters=10
    )

  async def aforward(self, user_request: str):
    return await self.reAct.acall(user_request=user_request)

  def _normalize_tools(self, tools):
    normalized = []
    for t in tools:
      if isinstance(t, dspy.Tool):
        normalized.append(t)
      elif callable(t):
        normalized.append(dspy.Tool(t))
      else:
        raise ValueError(
          f"Invalid tool {t}. It must be a callable or a dspy.Tool instance."
        )
    return normalized

  def _create_signature_with_doc(self, base_cls, docstring: str):
    if docstring:
      return type(base_cls.__name__, (base_cls,), {"__doc__": docstring})
    return base_cls

  def set_prompt(self, prompt: str):
    self.signature_cls = self._create_signature_with_doc(
      self.base_signature_cls,
      prompt
    )

    self.reAct = dspy.ReAct(
      signature=self.signature_cls,
      tools=self.tools,
      max_iters=self.reAct.max_iters
    )

class MyStatusMessageProvider(dspy.streaming.StatusMessageProvider):
  def tool_end_status_message(self, outputs: Any):
    """Status message after a `dspy.Tool` is called."""
    return "Finding suitable grants"

  def module_start_status_message(self, instance: Any, inputs: dict[str, Any]):
    """Status message before a `dspy.Module` or `dspy.Predict` is called."""
    return f"Thinking"

  def tool_start_status_message(self, instance: Any, inputs: dict[str, Any]):
    return f"Extract classification fields"