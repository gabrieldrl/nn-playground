# ![NN Playground](Marketing/nn-header.jpg)

Building a neural network playground - a visual canvas where you can build, train, test and iterate on MLPs with full observability.

As neural networks (especially Large Language Models) get bigger and start saturating benchmarks like [ARC-AGI](https://arcprize.org/blog/oai-o3-pub-breakthrough#:~:text=Moreover%2C%20ARC%2DAGI%2D1,that%20highlight%20current%20AI%20limitations.) and [MMLU](https://www.kaggle.com/benchmarks/open-benchmarks/mmlu), the vibe shifts from: *“Wow — this is impressive! ChatGPT is nearly as clever as me!”* to: *“Okay… but what is it actually doing?”*

We mostly understand **how** these models run (tokens in → encoding → layers of attention and MLPs → decoding → tokens out). But we still don’t really understand **why** a particular answer appears, or what internal “strategy” the model is using to get there.

That’s why interpretability research is so interesting right now. Recent work from [Anthropic](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) is beginning to observe the internal state of LLMs — from understanding hidden goals in misaligned models, to [finding Claude 3.5 Haiku has memorised the addition table for single-digit numbers](https://transformer-circuits.pub/2025/attribution-graphs/biology.html#dives-addition), to [controlling and injecting character traits](https://www.anthropic.com/research/persona-vectors) post-training.

[Project and write-up](https://gdrl.dev/projects/neural-network-playground) · [Live version](https://nn-playground.gdrl.dev)
