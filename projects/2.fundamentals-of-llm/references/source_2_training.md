# Reference 2: The LLM Training Pipeline (Pre-training & Scaling Laws)
**Key Works:** Kaplan et al. (2020) "Scaling Laws for Neural Language Models", Hoffmann et al. (2022) "Training Compute-Optimal Large Language Models (Chinchilla)", Llama 3 Team (2024)

### Summary & Core Technical Insights
The modern LLM training pipeline follows three strict phases:
1. **Self-Supervised Pre-Training:**
   - Objective: Next-Token Prediction via Causal Language Modeling.
   - Loss Function: Cross-Entropy Loss:
     $$\mathcal{L}(\theta) = -\sum_{t=1}^T \log P_\theta(w_t \mid w_1, \dots, w_{t-1})$$
   - Compute-Optimal Scaling (Chinchilla Laws): Optimal allocation dictates scaling parameters $N$ and tokens $D$ in equal proportion $N \propto D$.

2. **Supervised Fine-Tuning (SFT):**
   - Objective: Adapt base pre-trained models to prompt-response formats using curated instruction datasets.
   - Controls output structure, tone, and multi-turn conversational norms.
