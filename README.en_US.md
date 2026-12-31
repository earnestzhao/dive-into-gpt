# Dive-Into-GPT

- A C++ learning project to build GPT from scratch.

- A record of my journey learning, understanding, exploring, and implementing LLMs.

- Implementing the core algorithms from scratch, without relying on any LLM-related libraries.

- Complete technical explanations and runnable code.

- Starting with the fundamentals, then moving on to optimization, abstraction, and GPU programming.

## Compile and Run

In the directory of each version ([v0](v0) is the only available version for now), execute `make` to compile, and enter `build` directory to find out executable files to execute.

## Latest Update

*December 19, 2026*

*v0_08 Understanding Transformer Attention Computation in Depth*

## Articles

### Part I: Fundamentals and a Minimal Implementation (V0)

1. [What Are the Main Components of a Complete LLM?](docs/v0_01.md)
2. [Understanding and Implementing a Tokenizer](docs/v0_02.md)
3. [Understanding and Implementing Embedding](docs/v0_03.md)
4. (Placeholder) Bonus Chapter: Static Word Embeddings
5. [Vector Dot Products, Linear Transformations, and Matrix Multiplication](docs/v0_05.md)
6. [Transformer Block and Its Basic Operators](docs/v0_06.md)
7. [The Design Philosophy of Attention](docs/v0_07.md)
8. [Understanding Transformer Attention Computation in Depth](docs/v0_08.md)
9. (Coming soon!) Breaking Down the FFN

*To be continued...*

## Preface

Wednesday, November 30, 2022, was my 155th day in the United States. It was a bitterly cold day in New York City. I took the ferry across the Hudson River from Hoboken, New Jersey, to Midtown Manhattan for work. The late-November wind roared across the river and howled in my ears. I stood leaning against the railing on the open-air upper deck, my hair and clothes blown into a complete mess. If my colleague LMT-LHH-FatH had seen me, she would have had just one verdict: "This guy must be out of his mind."

As it turned out, I wasn't the only one losing my mind that day. Across the North American tech industry, countless people were about to find themselves just as disheveled as I was on that freezing deck -- only their wind was the wind of change. The first version of ChatGPT was released that very day, sweeping all of us into an AI era we could no longer avoid.

In the years that followed, large language models and the AI agents built around them rapidly swept across the world. My colleague LMT-LHH-FatH, who so often declared that other people had lost their minds, was swept up in the excitement herself. She threw herself into learning about and building AI agents. And she didn't stop there. Having become a little wave in this technological tide, she started pulling others along with her. I was one of them.

Her attempts to pull me in sounded something like this: "All you ever do is worry about your company's business logic and debug code. You can't afford not to learn AI anymore! Look at me and my team -- we're already at the forefront, building all kinds of cool things with AI agents. If you don't start learning, the world will leave you behind. AI and other engineers will replace you, and you can forget about ever finding another job!"

Fortunately, I'm not the type to accept that sort of argument without question. So I took a look at AI agent development for myself and came away somewhat disappointed. Some context management, a bit of knowledge and document management, a few tools, and then feeding the whole lot into an LLM as if stuffing a goose. Was that really enough to keep someone from being left behind? Besides, LMT-LHH-FatH, if you could cobble something together in three days, what makes you think someone else -- or AI itself -- couldn't replace you?

With that question in mind, I began my journey into AI. I can be rather stubborn: when I don't understand the principles behind something, when I can't make sense of it logically, it bothers me to no end. I found the underlying mechanics of large language models far more fascinating than AI agents. Understanding what happens beneath the surface also helped ease the helpless feeling of calling into a black box. On top of that, my engineer friend Alex Liu, who works on the West Coast, gave me a boost of confidence in his own distinctive way. So I decisively set AI agents aside and started digging deeper into LLMs.

Thanks to that stubborn streak, learning AI has been a difficult, sometimes painful journey, but one punctuated by moments of genuine joy. At first, I knew next to nothing and had to struggle through linear algebra, one daunting obstacle after another. After studying for a while, I began to understand a little more, and with that came my own confusions, questions, ideas, calculations, and notes. Eventually, I built my first small model from scratch in C++. The first time my tests passed and confirmed that the gradients were correct; the first time I watched the loss steadily decrease as I kept tuning the learning rate; the first time the model generated text that was silly but at least not entirely repetitive, those moments finally replaced the discomfort of not understanding the fundamentals with the sheer satisfaction of figuring things out from the ground up. Life suddenly seemed a little brighter.

I think that journey, from the frustration of not understanding to the joy of finally seeing some light, is worth remembering. So I've decided to share how I learned and built things from scratch: what I studied, what I thought about, what confused me, and the problems I encountered along the way. I hope to share as much of it as possible with you, whether you're reading this on a screen or in a book, if you too enjoy diving deep, understanding the underlying principles, and making sure things make logical sense. And, of course, I'm writing this for my past self as well.

## Roadmap

After giving it a lot of thought, I've decided to divide this series into five parts.

### Part I: Fundamentals and a Minimal Implementation (V0)

In this part, I'll share my understanding of the fundamental principles of LLMs and the algorithms behind them. Starting from the absolute basics, without relying on any LLM-related libraries, I'll build a minimal Transformer V0 that can be trained, tested, and used to generate text. We'll explore how a Transformer works, the purpose and mechanics of each step in the forward pass, how to derive the matrices needed for backpropagation, how to verify that the gradients are correct, and how to generate text. Of course, I'll also share the implementation problems I ran into and how I solved them.

### Part II: Performance Analysis and Incremental Optimization (V1)

Starting with the minimal V0 implementation, we'll analyze its performance, identify opportunities for optimization, and implement improvements step by step. You'll see how I profile the code and locate bottlenecks, how I approach each optimization, and how performance changes afterward. This part will also introduce features not implemented in V0, such as multi-layer Transformers and multi-head attention.

### Part III: The Power of Abstraction (V2)

By this point, you may have noticed that a great deal of calculation and derivation has to be done before writing the code. Whenever the computation graph or parallelization strategy changes, many of those calculations must be revisited. That's a lot of work, and it's easy to make mistakes. In this part, we'll explore how to build a simple model framework. With the right abstractions, framework structures, and reusable components, we can make model designs easier to change, and spare ourselves a mountain of scratch paper covered in derivations.

### Part IV: Entering the World of GPUs (V3)

Few hardware products have developed as rapidly in the LLM era as GPUs. Their extraordinary computing power has, in turn, helped propel LLMs forward. How do GPUs actually work? What does their performance model look like? Where are the bottlenecks, and how can we make the most of the hardware? These are enduring questions for AI systems engineers. I'll try to implement and optimize selected parts of V0, V1, and V2 on GPUs. As in the earlier parts, I'll aim to explain the underlying principles and implementation details, using runnable, testable code to explore how things really work. The goal is to build a solid foundation for designing GPU-based LLM systems later on.

### Part V: Learning from Production-Grade Code

As we study the principles and build our own implementations, we're bound to encounter problems that need solving but are difficult to solve well. That's when it's time to look for answers in mature, real-world frameworks and libraries. I'll collect some of those questions, and together we'll examine how established projects address them. The process of finding answers is itself a chance to learn and improve. When a problem we've thought deeply about meets a mature solution, whether it's a carefully considered design, an ingenious algorithm, or simply a trade-off, we may come away feeling just a little smarter.

### About Updates

I know this is a substantial challenge, and it may take years to complete. Along the way, I'll have plenty more to learn myself, and sometimes I'll probably be learning something just before writing about it. Mistakes and omissions are therefore inevitable, and I sincerely welcome corrections and feedback. I also have a day job, and earning a living and supporting my family have to come first, so updates may be slow. I'll do my best to publish one article a week (with 75% probability), and I hope you'll understand if I can't always keep that pace. I'll keep the latest update and the list of published articles near the top of this README so they're easy to find. Thank you very much for your support.

## Copyright and License

- This project is licensed under the [Apache License 2.0](code_license/LICENSE), **EXCEPT for the contents of the docs/ directory and README\*.md of the root directory**.

- **All original articles, illustrations, and other educational materials in the docs/ directory and README\*.md of the root directory are EXCLUDED from the Apache License 2.0**.

- Copyright (c) 2026 Earnest Zhao (GitHub username: earnestzhao). All rights reserved.

- Readers are welcome to read, study, and share links to these materials. Unauthorized reproduction, republication, redistribution, translation, or adaptation is prohibited, except as permitted by applicable law.

- See [docs/COPYRIGHT](docs/COPYRIGHT) for details.
