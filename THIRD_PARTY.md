# Third-party code

The Spider execution comparator is vendored from the [Spider test-suite evaluator at e97acc5](https://github.com/taoyds/test-suite-sql-eval/tree/e97acc546ecbee8fa27fa8dbf025ef61493a876c) under Apache-2.0. Its license is included next to the vendored Python modules. Unified-SQL uses a relative import and selects the original test database file in the benchmark runner.

The BIRD execution scorer follows the official result-set equality protocol. [BIRD evaluation sources](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/bird/llm)
