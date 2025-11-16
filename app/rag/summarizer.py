from textwrap import dedent
summarizer_prompt_template = dedent("""    You are an expert summarizer for Supreme Court judgments. Read the judgment below and produce:

- A 2–3 sentence summary of the facts.
- The holding (ratio decidendi) stated clearly.
- The key legal principles the Court relied upon.
- Any final orders or directions issued.

Judgment text:
{judgment_text}

Provide the final answer as clear and concise bullet points.
""")
from app.llm.hf_async_llm import HFAsyncLLM

def build_judgment_summarizer_chain(llm: HFAsyncLLM):
    async def chain(inputs):
        prompt = summarizer_prompt_template.format(judgment_text=inputs.get('judgment_text',''))
        out = await llm._acall(prompt)
        return out
    return chain
