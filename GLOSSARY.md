# RAGwise

RAGwise answers questions using a research corpus and can reuse answers through its semantic cache.

## Language

**First question**

A question with no prior conversation messages and no summary of earlier messages.

**Follow-up question**

A question with prior conversation messages, a summary of earlier messages, or both.

**Research question**

A question whose answer needs evidence from the research corpus.

**Conversational request**

A request that can be answered directly from the conversation, such as a greeting or a request to summarize the chat.

**Cache case**:
A seed query and a probe query with an expected cache outcome for the probe. A case may specify conditions that affect that outcome.
_Avoid_: Unit test

**Seed query**:
The first query in a cache case. Its response may become available for reuse by the probe query.

**Probe query**:
The query whose cache outcome is measured after the seed query in the same cache case.

**Boundary case**:
A cache case with no required hit or miss. Its observed outcome is recorded without a pass or fail verdict.

**Miss without request failure (`miss_no_error`)**:
The expected outcome of a cache case in which the lookup fails and the probe still receives an answer.
