# English vs. Azerbaijani Tokenization Cost

Reproducible code, data summary, and paper comparing token counts and API costs for English (`eng_Latn`) and North Azerbaijani (`azj_Latn`) across six tokenizers using the FLORES-200 `devtest` benchmark (1,012 parallel sentence pairs).

## Summary of results

| Tokenizer | Vocab size | EN tokens | AZ tokens | Ratio (AZ/EN) |
| :--- | ---: | ---: | ---: | ---: |
| OpenAI `r50k_base` (GPT-3) | 50,257 | 27,044 | 93,586 | 3.46× |
| OpenAI `cl100k_base` (GPT-4) | 100,277 | 27,182 | 71,695 | 2.64× |
| Alibaba Qwen2.5 | 151,665 | 27,621 | 68,811 | 2.49× |
| Meta Llama 3 | 128,256 | 27,171 | 65,646 | 2.42× |
| OpenAI `o200k_base` (GPT-4o) | 200,019 | 26,873 | 46,043 | 1.71× |
| XLM-RoBERTa (Unigram) | 250,002 | 30,661 | 35,170 | 1.15× |

At one million standard requests (500 English-equivalent input tokens and 250 output tokens), the token gap adds $2,675.25 on GPT-4o (`o200k_base`) and $20,470.00 on GPT-4 Turbo (`cl100k_base`).

## Files

- `cost_of_language_en_az.md` — full manuscript
- `run_experiment.py` — script that downloads FLORES-200 `devtest`, runs all six tokenizers, and writes `results.json`
- `results.json` — raw counts, per-sentence ratio statistics, word splits, and cost tables

## Reproducing the experiment

Requires Python 3.11+ and the packages below:

```bash
pip install tiktoken tokenizers requests
python run_experiment.py
```

The script downloads `eng_Latn.devtest` and `azj_Latn.devtest` from FLORES-200 into `data/` and regenerates `results.json`.
