# The cost of language: token counts and API prices in English and Azerbaijani

**Author:** [Your Name]  
**Affiliation:** [Your Affiliation or Independent Researcher]  
**Contact:** [Your Email]  
**Date:** [Month Year]  
**Code and Data:** The Python script (`run_experiment.py`) and raw outputs (`results.json`) are archived alongside this paper.

## Abstract

Commercial large language models (LLMs) bill users per token rather than per word or per sentence. Because most production tokenizers are trained mostly on English, users working in other languages often pay more to process the same text. This study measures that gap for North Azerbaijani (`azj_Latn`) against English (`eng_Latn`). I tokenized all 1,012 parallel sentence pairs from the FLORES-200 `devtest` benchmark with six tokenizers: OpenAI's `r50k_base`, `cl100k_base`, and `o200k_base`, Meta's Llama 3, Alibaba's Qwen2.5, and XLM-RoBERTa. Azerbaijani took more tokens than English in every tokenizer, with corpus-level ratios from 1.15× (XLM-RoBERTa) to 3.46× (`r50k_base`). Among current frontier LLM tokenizers, the ratio was 1.71× in `o200k_base`, 2.42× in Llama 3, and 2.49× in Qwen2.5. At published OpenAI API rates, this difference adds \$2,675.25 per one million standard requests (500 English-equivalent input tokens and 250 output tokens) on GPT-4o and \$20,470.00 on GPT-4 Turbo. Because Azerbaijani text is only 8.9% longer in characters than English, the extra cost comes from tokenizer vocabulary design rather than from the length of Azerbaijani itself.

## 1. Introduction

Commercial large language models (LLMs) such as GPT-4o do not read letters or whole words directly. Before the neural network runs, a tokenizer splits the text into numbered pieces called *tokens* (Sennrich et al., 2016; Radford et al., 2019). Common English words like *water* or *country* usually map to a single token. Rare words, or words from languages with less data in the tokenizer's training corpus, break into smaller pieces, sometimes down to single characters or raw UTF-8 bytes.

API providers bill per million input and output tokens, so token counts set the bill. Providers also measure context-window limits in tokens, and generation speed depends on how many output tokens a model must produce (Vaswani et al., 2017; Petrov et al., 2023). If one language takes twice as many tokens as English for the same meaning, an application in that language costs twice as much per call, fits half as much text into a prompt, and takes longer to finish a reply.

Azerbaijani is spoken by tens of millions of people in Azerbaijan and neighboring regions, yet it has limited coverage in mainstream NLP benchmarks (Joshi et al., 2020). In the Republic of Azerbaijan, it uses a 32-letter Latin alphabet (`azj_Latn`). Two features of the language strain English-heavy tokenizers: Azerbaijani is agglutinative, stacking chains of grammatical suffixes onto a single root, and it includes seven non-ASCII letters (`ə`, `ğ`, `ı`, `ö`, `ş`, `ü`, `ç`) that each take two bytes in UTF-8.

Developers and researchers are building more AI tools for Azerbaijani, but exact token ratios and dollar costs across current production tokenizers are rarely measured in one reproducible study. This paper asks three questions:

1. How many more or fewer tokens does Azerbaijani use than English for the same meaning?
2. How much does this ratio vary across six widely used tokenizers?
3. What does this gap mean for API costs at one million requests?

## 2. Related work

Modern LLMs use subword tokenization. Gage (1994) introduced Byte-Pair Encoding (BPE) as a data compression algorithm, and Sennrich et al. (2016) adapted it to neural machine translation to handle rare words inside a fixed vocabulary. Radford et al. (2019) moved to byte-level BPE in GPT-2 so that any Unicode string could be encoded without unknown-token errors. SentencePiece (Kudo & Richardson, 2018) takes a language-independent approach on raw text and supports the Unigram language model algorithm (Kudo, 2018). Bostrom and Durrett (2020) found that Unigram splits align more closely with word morphology than greedy BPE merges.

Shared subword vocabularies do not treat all languages equally. Rust et al. (2021) showed that multilingual models such as mBERT and XLM-R lose accuracy on underrepresented languages partly because their tokenizers over-segment those languages. Limisiewicz et al. (2023) found that poor vocabulary allocation hurts word-level tasks like part-of-speech tagging and dependency parsing. Liang et al. (2023) built XLM-V with a one-million-token vocabulary to reduce over-segmentation for low-resource languages.

In 2023, two studies examined tokenization as an economic problem. Petrov et al. (2023) compared parallel translations across languages and reported token-length ratios of up to 15×; longer sequences raise API bills, shrink effective context windows, and slow down inference. Ahia et al. (2023) tested OpenAI's commercial API across 22 languages and found that speakers of underrepresented languages pay much more for the same semantic content, often in regions with lower average purchasing power.

Later studies tested tokenizer design at LLM training scale. Ali et al. (2024) trained 24 models at 2.6B parameters and found that reusing an English-centric tokenizer for multilingual training lowers downstream scores and increases training cost by up to 68%. Dagan et al. (2024) showed that vocabulary size, pre-tokenization patterns, and training-data balance affect both generation speed and effective context length. For Turkic languages, Toraman et al. (2023) compared five tokenization strategies in Turkish (a close Oghuz Turkic relative of Azerbaijani) and found that morphologically aware segmentation competes well with standard subword tokenizers.

Since Petrov et al. (2023) and Ahia et al. (2023), both commercial and open-weight tokenizers have changed, including OpenAI's 200k-token `o200k_base`, Meta's Llama 3 (Dubey et al., 2024), and Alibaba's Qwen2.5 (Yang et al., 2024). This study gives an updated, reproducible comparison for English and Azerbaijani.

## 3. Method

### 3.1 Parallel corpus

I used the `devtest` split of FLORES-200 (NLLB Team et al., 2022; Goyal et al., 2022), which contains sentences from English Wikimedia articles on news, travel, and general topics, translated by professional human translators into 200 languages. Selecting English (`eng_Latn`) and North Azerbaijani (`azj_Latn`) gives $n = 1,012$ aligned sentence pairs. I stripped only trailing newline characters and did not filter, lowercase, or normalize punctuation, so every tokenizer received the published UTF-8 text as is.

Across the 1,012 pairs, the English text has 21,901 whitespace-delimited words (mean 21.64 words per sentence) and 131,966 characters. The Azerbaijani text has 19,105 words (mean 18.88 words per sentence) and 143,739 characters. For the same meaning, Azerbaijani uses 12.8% fewer words (0.872×) and 8.9% more characters (1.089×) than English. Within the Azerbaijani corpus, 18.73% of all alphabetic characters are non-ASCII letters (`ə`, `ğ`, `ı`, `ö`, `ş`, `ü`, `ç` and their uppercase forms).

### 3.2 Tokenizers and software versions

I ran all experiments in Python 3.11.9 using `tiktoken` (version 0.14.0) and Hugging Face `tokenizers` (version 1.0.1), testing six tokenizers:

1. OpenAI `r50k_base` (byte-level BPE, 50,257 tokens): used by GPT-3.
2. OpenAI `cl100k_base` (byte-level BPE, 100,277 tokens): used by GPT-3.5 Turbo and GPT-4 / GPT-4 Turbo (OpenAI, 2023).
3. OpenAI `o200k_base` (byte-level BPE, 200,019 tokens): used by GPT-4o and GPT-4o-mini.
4. Meta Llama 3 (`NousResearch/Meta-Llama-3-8B`, byte-level BPE, 128,256 tokens; Dubey et al., 2024).
5. Alibaba Qwen2.5 (`Qwen/Qwen2.5-7B-Instruct`, byte-level BPE, 151,665 tokens; Yang et al., 2024).
6. XLM-RoBERTa (`xlm-roberta-base`, SentencePiece Unigram, 250,002 tokens): a multilingual baseline trained on 100 languages including Azerbaijani.

For the Hugging Face tokenizers, I turned off special boundary tokens (`add_special_tokens=False`) so that all counts reflect pure text encoding on the same basis as `tiktoken`.

### 3.3 Metrics and cost scenarios

For each tokenizer, I computed the corpus token ratio (total Azerbaijani tokens divided by total English tokens across all 1,012 pairs), the per-sentence ratio distribution (median, interquartile range, minimum, and maximum), and fertility (total tokens divided by total whitespace-delimited words; Rust et al., 2021).

To estimate costs at 1,000,000 API requests, I used published standard OpenAI API rates (checked [DATE]): GPT-4o (`o200k_base`, \$2.50 per 1M input tokens / \$10.00 per 1M output tokens), GPT-4o-mini (`o200k_base`, \$0.15 / \$0.60), and GPT-4 Turbo (`cl100k_base`, \$10.00 / \$30.00). I modeled two workloads:

- Scenario 1 (single-sentence input): each request sends one sentence at the dataset's mean token length, with no output tokens billed.
- Scenario 2 (standard request): each English request uses 500 input tokens and 250 output tokens; each Azerbaijani request scales both counts by the tokenizer's measured corpus ratio.

## 4. Results

### 4.1 Token counts and ratios

Every tokenizer used more tokens for Azerbaijani than for English, though the ratio varied by a factor of three from lowest to highest (Table 1).

**Table 1. Token counts, corpus ratios, sentence-level distributions, and fertility on FLORES-200 `devtest` ($n = 1,012$ sentence pairs).**

| Tokenizer | Vocab Size | Total EN Tokens | Total AZ Tokens | Corpus Ratio (AZ/EN) | Median Ratio (IQR) | Min–Max Ratio | EN Fertility (tok/word) | AZ Fertility (tok/word) | % Sentences AZ > EN |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| OpenAI `r50k_base` (GPT-3) | 50,257 | 27,044 | 93,586 | **3.46×** | 3.43 (2.93–4.00) | 1.37–7.21 | 1.23 | 4.90 | 100.0% |
| OpenAI `cl100k_base` (GPT-4) | 100,277 | 27,182 | 71,695 | **2.64×** | 2.64 (2.25–3.03) | 1.20–5.26 | 1.24 | 3.75 | 100.0% |
| Alibaba Qwen2.5 | 151,665 | 27,621 | 68,811 | **2.49×** | 2.49 (2.12–2.88) | 1.12–5.26 | 1.26 | 3.60 | 100.0% |
| Meta Llama 3 | 128,256 | 27,171 | 65,646 | **2.42×** | 2.39 (2.06–2.77) | 1.00–5.21 | 1.24 | 3.44 | 99.9% |
| OpenAI `o200k_base` (GPT-4o) | 200,019 | 26,873 | 46,043 | **1.71×** | 1.70 (1.50–1.92) | 0.89–3.21 | 1.23 | 2.41 | 99.7% |
| XLM-RoBERTa (Unigram) | 250,002 | 30,661 | 35,170 | **1.15×** | 1.14 (1.00–1.28) | 0.63–2.19 | 1.40 | 1.84 | 74.3% |

English totals barely moved across the five BPE tokenizers (26,873 to 27,621 tokens; 1.23 to 1.26 tokens per word). Azerbaijani totals varied widely across the same models, dropping from 93,586 tokens in `r50k_base` to 46,043 in `o200k_base`, and down to 35,170 in XLM-RoBERTa.

Moving from `cl100k_base` (100k tokens) to `o200k_base` (200k tokens) cut Azerbaijani token counts by 35.8% (from 71,695 to 46,043) and brought the ratio down from 2.64× to 1.71×. A larger vocabulary did not always mean a lower ratio: Qwen2.5 (151,665 tokens) had a slightly higher ratio (2.49×) than Llama 3 (128,256 tokens, 2.42×).

At the sentence level, the gap held almost everywhere in the BPE models. In `r50k_base`, `cl100k_base`, and Qwen2.5, all 1,012 sentences took more tokens in Azerbaijani than in English. In `o200k_base`, 99.7% of sentences were longer in Azerbaijani. One of the three exceptions was sentence #230 (*"The program started at 8:30 p.m. local time (15.00 UTC)."*), which used 19 tokens in English and 17 in Azerbaijani because the Azerbaijani version used 24-hour time (*20:30-da*) without *p.m.*

### 4.2 Word-level segmentation examples

Table 2 lists token counts for six Azerbaijani words across all six tokenizers.

**Table 2. Token counts for six representative Azerbaijani words across tokenizers.**

| Azerbaijani Word | English Gloss | `r50k_base` | `cl100k_base` | Llama 3 | Qwen2.5 | `o200k_base` | XLM-RoBERTa |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Azərbaycan* | Azerbaijan | 6 | 5 | 5 | 5 | 1 | 1 |
| *təhsil* | education | 5 | 4 | 4 | 4 | 2 | 1 |
| *iqtisadiyyat* | economy | 6 | 6 | 6 | 6 | 4 | 1 |
| *əməkdaşlıq* | cooperation | 11 | 8 | 7 | 8 | 4 | 1 |
| *universitetlərimizdə* | in our universities | 12 | 9 | 9 | 9 | 5 | 3 |
| *məlumatlandırılması* | being informed | 12 | 8 | 6 | 6 | 5 | 2 |

In `r50k_base`, the letter `ə` is not a merged character in the vocabulary, so each occurrence splits into two raw UTF-8 byte tokens. As a result, the 10-letter word *əməkdaşlıq* breaks into 11 tokens (more tokens than letters). In `o200k_base`, *Azərbaycan* is a single token, and *universitetlərimizdə* splits into five pieces (`univers` + `itet` + `lər` + `imiz` + `də`) that line up with its plural (`-lər`), possessive (`-imiz`), and locative (`-də`) suffixes. XLM-RoBERTa encodes four of the six words as single tokens and splits *universitetlərimizdə* into three (`▁universitet` + `lərimiz` + `də`).

### 4.3 Cost impact at one million requests

At one million standard requests (500 English-equivalent input tokens and 250 output tokens), running in Azerbaijani instead of English adds \$2,675.25 on GPT-4o and \$20,470.00 on GPT-4 Turbo (Table 3). On GPT-4o-mini, the dollar surcharge is smaller (+\$160.51), while the relative markup stays 71.3%.

**Table 3. Estimated API costs (USD) for 1,000,000 requests in English vs. Azerbaijani.**

| Model (Tokenizer) | Published Rate (In / Out per 1M) | Workload Scenario | English Cost (USD) | Azerbaijani Cost (USD) | Extra Cost for AZ (USD) |
| :--- | :---: | :--- | ---: | ---: | ---: |
| GPT-4o (`o200k_base`) | \$2.50 / \$10.00 | Scenario 1: 1 sentence input | \$66.38 | \$113.75 | +\$47.38 (+71.3%) |
| GPT-4o (`o200k_base`) | \$2.50 / \$10.00 | Scenario 2: 500 in / 250 out* | \$3,750.00 | \$6,425.25 | +\$2,675.25 (+71.3%) |
| GPT-4o-mini (`o200k_base`) | \$0.15 / \$0.60 | Scenario 1: 1 sentence input | \$3.98 | \$6.83 | +\$2.84 (+71.3%) |
| GPT-4o-mini (`o200k_base`) | \$0.15 / \$0.60 | Scenario 2: 500 in / 250 out* | \$225.00 | \$385.51 | +\$160.51 (+71.3%) |
| GPT-4 Turbo (`cl100k_base`) | \$10.00 / \$30.00 | Scenario 1: 1 sentence input | \$268.60 | \$708.40 | +\$439.80 (+163.8%) |
| GPT-4 Turbo (`cl100k_base`) | \$10.00 / \$30.00 | Scenario 2: 500 in / 250 out* | \$12,500.00 | \$32,970.00 | +\$20,470.00 (+163.8%) |

*\*Scenario 2 scales Azerbaijani input and output tokens by the measured corpus ratio (1.7134× for `o200k_base`, giving 856.7 input and 428.4 output tokens; 2.6376× for `cl100k_base`, giving 1,318.8 input and 659.4 output tokens).*

## 5. Discussion

### 5.1 Causes supported by the data

In FLORES-200, Azerbaijani uses 12.8% fewer words and 8.9% more characters than English, and XLM-RoBERTa encodes the Azerbaijani corpus at 1.15×. Ratios above 2× therefore come from tokenizer vocabulary allocation rather than from the length of Azerbaijani text.

Vocabulary size helps, as shown by the drop from `cl100k_base` (100k, 2.64×) to `o200k_base` (200k, 1.71×), but training-data balance matters as well. Qwen2.5 has 23,409 more vocabulary entries than Llama 3, yet scores slightly worse on Azerbaijani (2.49× vs. 2.42×). Because the exact tokenizer training mixtures are not public, this remains a hypothesis; a likely reason is that Qwen2.5 devotes more of its vocabulary to Chinese and East Asian scripts, leaving fewer merges for Turkic Latin-script subwords.

Non-ASCII letters and agglutinative morphology compound each other in English-centric BPE. Nearly one in five Azerbaijani letters (18.73%) is non-ASCII. When a tokenizer lacks common merges containing `ə`, `ş`, `ğ`, or `ı`, words break at every diacritic, keeping frequent suffixes (`-lər`, `-imiz`, `-də`, `-lıq`) from forming single tokens. Upgrading from `r50k_base` to `o200k_base` removed byte-level splits on `ə` and added common Azerbaijani stems and suffixes, cutting the token ratio in half.

### 5.2 Practical effects beyond billing

These ratios also reduce effective context size and increase latency, as Petrov et al. (2023) and Ahia et al. (2023) reported for other languages.

A 128,000-token context window holds about 104,000 English words in `o200k_base` (at 1.23 tokens/word), compared to roughly 53,100 Azerbaijani words (at 2.41 tokens/word) and 37,200 Azerbaijani words in Llama 3 (at 3.44 tokens/word). Long-document summarization and retrieval-augmented generation (RAG) pipelines therefore fit fewer Azerbaijani pages per call.

Autoregressive models also generate one token per step. Producing an Azerbaijani reply with the same meaning as an English reply takes roughly 71% more decoding steps on `o200k_base` and 142% more on Llama 3, assuming comparable verbosity. Whether models actually generate shorter or longer responses when prompted in Azerbaijani was not tested here.

### 5.3 Translation expansion as a confounder

Across all six tokenizers, the highest-ratio pair was FLORES-200 sentence #48 (*"Hu encouraged developing countries 'to avoid the old path of polluting first and cleaning up later.'"*). Its ratio reached 7.21× in `r50k_base`, 3.21× in `o200k_base`, and 2.19× in XLM-RoBERTa. In the Azerbaijani translation, the human translator expanded the short English idiom into a more explicit 22-word clause. Reporting corpus ratios and interquartile ranges (1.50–1.92 for `o200k_base`) prevents a handful of expanded translations from skewing the overall estimate.

## 6. Limitations and conclusion

These results come from formal Wikimedia prose in FLORES-200; social media posts, informal Azerbaijani (often typed with ASCII substitutes like *e* for *ə* or *sh* for *ş*), and technical text may behave differently. The study also covers only North Azerbaijani in the Latin script (`azj_Latn`), not South Azerbaijani in the Perso-Arabic script (`azb_Arab`), where segmentation in Latin-centric tokenizers is likely higher.

Scenario 2 assumes that model-generated Azerbaijani outputs scale at the same ratio as human translations, though real models may be more or less verbose in Azerbaijani. API prices also change over time and exclude prompt-caching or batch discounts. Finally, lower token counts do not guarantee better answers; a cheaper tokenizer only helps if the underlying model produces accurate Azerbaijani.

Across 1,012 parallel sentences, Azerbaijani uses 1.71× to 3.46× as many tokens as English in five widely used BPE tokenizers, compared to 1.15× in XLM-RoBERTa. Newer vocabularies like `o200k_base` have narrowed the gap since 2023, yet Azerbaijani applications still pay 71% more per request on GPT-4o (+\$2,675.25 per million standard calls) and lose over 40% of their effective context window. Teams building Azerbaijani software can measure token fertility on sample prompts before picking a model to estimate both API cost and context capacity.

## References

1. Ahia, O., Kumar, S., Gonen, H., Kasai, J., Mortensen, D. R., Smith, N. A., & Tsvetkov, Y. (2023). Do all languages cost the same? Tokenization in the era of commercial language models. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023)*.
2. Ali, M., Fromm, M., Thellmann, K., Rutmann, R., Lübbering, M., Leveling, J., Klug, K., Ebert, J., Doll, N., Buschhoff, J., Jain, C., Weber, A. A., Jurkschat, L., Abdelwahab, H., John, C., Suarez, P. O., Ostendorff, M., Weinbach, S., Sifa, R., Kesselheim, S., & Flores-Herr, N. (2024). Tokenizer choice for LLM training: Negligible or crucial? *Findings of the Association for Computational Linguistics: NAACL 2024*.
3. Bostrom, K., & Durrett, G. (2020). Byte pair encoding is suboptimal for language model pretraining. *Findings of the Association for Computational Linguistics: EMNLP 2020*.
4. Dagan, G., Synnaeve, G., & Rozière, B. (2024). Getting the most out of your tokenizer for pre-training and domain adaptation. *arXiv preprint arXiv:2402.01035*.
5. Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., ... & Llama Team, AI @ Meta. (2024). The Llama 3 herd of models. *arXiv preprint arXiv:2407.21783*.
6. Gage, P. (1994). A new algorithm for data compression. *The C Users Journal*, 12(2), 23–38.
7. Goyal, N., Gao, C., Chaudhary, V., Chen, P.-J., Wenzek, G., Ju, D., Krishnan, S., Ranzato, M., Guzmán, F., & Fan, A. (2022). The FLORES-101 evaluation benchmark for low-resource and multilingual machine translation. *Transactions of the Association for Computational Linguistics*, 10, 522–538.
8. Joshi, P., Santy, S., Budhiraja, A., Bali, K., & Choudhury, M. (2020). The state and fate of linguistic diversity and inclusion in the NLP world. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020)*.
9. Kudo, T. (2018). Subword regularization: Improving neural network translation models with multiple subword candidates. *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL 2018)*.
10. Kudo, T., & Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*.
11. Liang, D., Gonen, H., Mao, Y., Hou, R., Goyal, N., Ghazvininejad, M., Zettlemoyer, L., & Khabsa, M. (2023). XLM-V: Overcoming the vocabulary bottleneck in multilingual masked language models. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023)*.
12. Limisiewicz, T., Balhar, J., & Mareček, D. (2023). Tokenization impacts multilingual language modeling: Assessing vocabulary allocation and overlap across languages. *Findings of the Association for Computational Linguistics: ACL 2023*.
13. NLLB Team, Costa-jussà, M. R., Cross, J., Çelebi, O., Elbayad, M., Heafield, K., ... & Wang, J. (2022). No language left behind: Scaling human-centered machine translation. *arXiv preprint arXiv:2207.04672*.
14. OpenAI. (2023). GPT-4 technical report. *arXiv preprint arXiv:2303.08774*.
15. Petrov, A., La Malfa, E., Torr, P. H. S., & Bibi, A. (2023). Language model tokenizers introduce unfairness between languages. *Advances in Neural Information Processing Systems (NeurIPS 2023)*, 36.
16. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners. *OpenAI Technical Report*.
17. Rust, P., Pfeiffer, J., Vulić, I., Ruder, S., & Gurevych, I. (2021). How good is your tokenizer? On the monolingual performance of multilingual language models. *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics (ACL 2021)*.
18. Sennrich, R., Haddow, B., & Birch, A. (2016). Neural machine translation of rare words with subword units. *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL 2016)*.
19. Toraman, Ç., Yilmaz, E. H., Şahinuç, F., & Özçelik, O. (2023). Impact of tokenization on language models: An analysis for Turkish. *ACM Transactions on Asian and Low-Resource Language Information Processing*, 22(4), Article 107, 1–21. https://doi.org/10.1145/3578707
20. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems (NeurIPS 2017)*, 30.
21. Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., ... & Qwen Team. (2024). Qwen2.5 technical report. *arXiv preprint arXiv:2412.15115*.
