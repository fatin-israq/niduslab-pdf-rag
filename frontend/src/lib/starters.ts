import type { StarterPrompt } from "./types";

export const BOOK_META = {
  title: "Machine Learning Essentials",
  pages: 48,
  tables: 15,
  figures: 18,
};

export const STARTER_PROMPTS: StarterPrompt[] = [
  {
    id: "mr-x-table",
    category: "Table",
    question: "Which algorithms are slow to scale to big data?",
    hint: "Structured lookup in Table A.1.1 (p. 47)",
  },
  {
    id: "mr-x-figure",
    category: "Figure",
    question: "Loan tree: income above 40k, debt ratio 0.5. Approve?",
    hint: "Vector branch trace in Figure 7.1.1 (p. 33)",
  },
  {
    id: "mr-x-calc",
    category: "Calculation",
    question: "House-price model: 70 m², 5 years old. Price?",
    hint: "Deterministic Python math + $1000 unit conversion (p. 16)",
  },
  {
    id: "mr-x-false-premise",
    category: "False Premise",
    question: "Does ridge regression set weights to exactly zero?",
    hint: "Refutes false assumption using Table 3.5.1 (p. 18)",
  },
  {
    id: "out-of-book-trap",
    category: "Out of Book",
    question:
      "How does Transformer multi-head rotary positional embedding (RoPE) work?",
    hint: "Verifies strict refusal with empty citations",
  },
];
