# Reference 13: Efficient Memory Management for Large Language Model Serving with PagedAttention
**Authors:** Woosung Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Ion Stoica (2023)
**arXiv:** [2309.06180](https://arxiv.org/abs/2309.06180)
**Associated Figures:** `diagrams/paged_attention_memory.png`

### Core Technical Insights
Traditional LLM inference engines allocate contiguous GPU memory buffers for the Key-Value (KV) cache based on maximum sequence length, causing up to 60-80% internal and external memory fragmentation.

PagedAttention introduces virtual memory page tables to LLM serving. Key-Value tensors are partitioned into fixed-size physical memory blocks allocated dynamically on-demand:
$$\text{BlockTable}(t) \to \text{PhysicalBlockId}$$
This eliminates memory fragmentation, allowing near 100% memory utilization and boosting throughput by $2\times - 4\times$ via dynamic parallel sequence batching.
