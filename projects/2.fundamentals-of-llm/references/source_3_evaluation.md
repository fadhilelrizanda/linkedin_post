# Reference 3: Measuring LLM Performance (MMLU, GSM8K, Benchmark Methodology)
**Key Works:** Hendrycks et al. (2021) "Measuring Massive Multitask Language Understanding (MMLU)", Cobbe et al. (2021) "Training Verifiers to Solve Math Word Problems (GSM8K)"

### Summary & Core Technical Insights
1. **MMLU (Massive Multitask Language Understanding):**
   - Comprises 57 subjects across STEM, humanities, social sciences, and professional domains.
   - Evaluates multi-task knowledge acquisition under 0-shot and 5-shot settings.

2. **GSM8K (Grade School Math 8K):**
   - 8,500 high-quality linguistically diverse grade school math word problems requiring 2–8 steps of multi-step quantitative reasoning.

3. **Evaluation Pitfalls:**
   - Data Contamination: Test sets leaking into pre-training corpora.
   - Benchmark Saturation: Frontier models achieving >90% accuracy driving the transition to harder benchmarks like MMLU-Pro and GPQA.
