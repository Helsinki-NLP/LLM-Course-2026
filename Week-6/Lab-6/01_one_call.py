"""One model call. The abstract is already in the prompt. There are no tools.

    python3 01_one_call.py
"""

from __future__ import annotations

import sys

from lab6lib.client import chat
from lab6lib.trace import Tracer, show_answer

# The public abstract of Vaswani et al., 2017. It is the whole input.
ABSTRACT = (
    "The dominant sequence transduction models are based on complex recurrent "
    "or convolutional neural networks that include an encoder and a decoder. "
    "The best performing models also connect the encoder and decoder through "
    "an attention mechanism. We propose a new simple network architecture, "
    "the Transformer, based solely on attention mechanisms, dispensing with "
    "recurrence and convolutions entirely. Experiments on two machine "
    "translation tasks show these models to be superior in quality while "
    "being more parallelizable and requiring significantly less time to train. "
    "Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation "
    "task, improving over the existing best results, including ensembles, by "
    "over 2 BLEU. On the WMT 2014 English-to-French translation task, our "
    "model establishes a new single-model state-of-the-art BLEU score of 41.8 "
    "after training for 3.5 days on eight GPUs, a small fraction of the "
    "training costs of the best models from the literature. We show that the "
    "Transformer generalizes well to other tasks by applying it successfully "
    "to English constituency parsing both with large and limited training data."
)

SYSTEM = (
    "Summarize the paper in the user message in a few sentences. "
    "Use only that text."
)


def main() -> None:
    tracer = Tracer("01_one_call")
    query = "Summarize this abstract."
    tracer.begin(query)
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"Title: Attention Is All You Need\n\nAbstract:\n{ABSTRACT}",
        },
    ]
    reply = chat(messages)
    messages.append(reply.message)
    tracer.generation(1, reply, messages)
    tracer.finish("no_tool_call", reply.content)
    show_answer(reply.content)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
