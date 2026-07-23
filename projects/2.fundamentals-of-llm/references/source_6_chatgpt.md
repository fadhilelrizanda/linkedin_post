# Reference 6: OpenAI GPT-4 & InstructGPT Alignment
**Authors:** OpenAI (2022/2023) "Training Language Models to Follow Instructions (InstructGPT)", "GPT-4 Technical Report"
**arXiv:** 2203.02155, 2303.08774

### Summary & Core Technical Insights
1. **InstructGPT / GPT-3.5 Alignment:**
   - Showed that a 1.3B aligned InstructGPT model was preferred over a 175B unaligned GPT-3 model.
   - Established the standard 3-step pipeline: Pre-training $\rightarrow$ SFT $\rightarrow$ RLHF (Reward Modeling + PPO).

2. **GPT-4 Architecture:**
   - Large-scale Mixture-of-Experts architecture optimized across distributed cluster infrastructure using FP16/FP8 precision.
