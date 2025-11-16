from textwrap import dedent
cross_reference_prompt_template = dedent("""    You are a senior legal analyst. A user asked the question:

{query}

You have these retrieved documents (each preceded by a 'Source:' line):

{docs}

TASK:
1) Cross-reference the materials. Identify where statutes, sections, and case-law align or conflict.
2) State the applicable legal principles and how they combine to answer the user's question.
3) If anything is uncertain, explain the uncertainty and cite the sources used.

Provide a concise, numbered answer with citations like [source:path#chunk].
""")
from app.llm.hf_async_llm import HFAsyncLLM

def build_cross_reference_chain(llm: HFAsyncLLM):
    async def chain(inputs):
        prompt = cross_reference_prompt_template.format(query=inputs.get('query',''), docs=inputs.get('docs',''))
        out = await llm._acall(prompt)
        return out
    return chain
