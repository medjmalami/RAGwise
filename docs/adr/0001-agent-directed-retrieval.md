# Agent-directed retrieval in the RAG graph

Cache routing stays in the graph. When the semantic cache is enabled, a first question checks it before generation and a hit ends the run. Follow-up questions bypass the cache. The agentic graph uses a new cache version because a hit would otherwise serve an answer produced under the previous retrieval policy.

On an uncached turn, `generate` uses one LLM to either answer or make a `retrieve` tool call. Each call supplies a search query and sets its own optional `paper_id` and `has_picture` filters. The graph executes the call in the separate `retrieve` node and loops back to `generate` with the result, so the same LLM can inspect it before answering or requesting another search. `generate` can request up to three executions of `retrieve` per turn, one at a time. A failed call consumes one of those three executions. `generate` can still run after the third execution to finish the answer.

`top_k` applies to each search. Each retrieval appends chunks in result order and deduplicates by `chunk_id`, retaining earlier chunks. The final answer uses the accumulated chunks in first-seen order for citation numbering. Retrieval failures preserve earlier evidence. When evidence is incomplete, the answer cites what it can verify and identifies the gaps. When there is no usable evidence, the reply distinguishes a search failure from a completed search that found no relevant evidence.

The chat streams the final answer with citations and figures tied to its sources. Buffer text when a model response could still contain a tool call. If it calls `retrieve`, discard the buffered text. If it answers, release the buffered text to the chat. A conversational reply can summarize earlier messages without retrieving or carrying over their citation numbers or figures.

Cache lookup and writes use the original question. Retrieval can reuse its embedding when the tool submits the original text. Only first-question responses with retrieved chunks can be written to the cache. The existing checks for empty answers, abstentions, rerank fallback, and image fallback still apply.
