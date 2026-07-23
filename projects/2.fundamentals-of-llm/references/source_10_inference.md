# Reference 10: Inference Acceleration (KV Caching & Speculative Decoding)
**Key Works:** Yaniv Leviathan et al. (2023) "Fast Inference from Transformers via Speculative Decoding", Woosuk Kwon et al. (2023) "Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)"

### Summary & Core Technical Insights
1. **Key-Value (KV) Caching:**
   - Autoregressive generation computes attention keys and values for new tokens incrementally.
   - Caching eliminates $\mathcal{O}(N^2)$ recomputation per step. Memory footprint per sequence:
     $$\text{KV Memory} = 2 \times b \times L \times n_{\text{layers}} \times d_{\text{head}} \times n_{\text{heads}} \times \text{bytes\_per\_element}$$

2. **Speculative Decoding:**
   - A smaller, fast "draft model" generates a candidate prefix of $K$ tokens.
   - The primary "target model" validates all $K$ tokens in a single parallel forward pass.
   - Accepts valid tokens while guaranteeing the exact same output probability distribution as standard autoregressive generation.
