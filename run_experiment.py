import json
import math
import os
import statistics
import sys
import tarfile
from pathlib import Path

import requests
import tiktoken
import tokenizers
from tokenizers import Tokenizer

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


def download_flores200():
    """Download FLORES-200 devtest split for English (eng_Latn) and North Azerbaijani (azj_Latn)."""
    eng_path = DATA_DIR / "eng_Latn.devtest"
    azj_path = DATA_DIR / "azj_Latn.devtest"
    if eng_path.exists() and azj_path.exists():
        return eng_path, azj_path

    # Try direct Hugging Face raw files first (fast, ~200 KB total)
    candidate_bases = [
        "https://huggingface.co/datasets/Muennighoff/flores200/resolve/main/devtest",
        "https://huggingface.co/datasets/facebook/flores/resolve/main/flores200_dataset/devtest",
    ]
    for base in candidate_bases:
        try:
            r_en = requests.get(f"{base}/eng_Latn.devtest", timeout=30)
            r_az = requests.get(f"{base}/azj_Latn.devtest", timeout=30)
            if r_en.status_code == 200 and r_az.status_code == 200:
                eng_path.write_text(r_en.text, encoding="utf-8")
                azj_path.write_text(r_az.text, encoding="utf-8")
                print(f"Downloaded FLORES-200 devtest from {base}")
                return eng_path, azj_path
        except Exception as exc:
            print(f"Mirror failed ({base}): {exc}")

    # Fallback: official Meta FLORES-200 tarball
    tar_path = DATA_DIR / "flores200_dataset.tar.gz"
    url = "https://tinyurl.com/flores200dataset"
    print(f"Downloading official FLORES-200 archive from {url} ...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tar_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)

    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.name.endswith("devtest/eng_Latn.devtest"):
                eng_path.write_bytes(tar.extractfile(member).read())
            elif member.name.endswith("devtest/azj_Latn.devtest"):
                azj_path.write_bytes(tar.extractfile(member).read())
    tar_path.unlink(missing_ok=True)
    return eng_path, azj_path


def load_hf_tokenizer(repo_id):
    tok = Tokenizer.from_pretrained(repo_id)
    return tok.compile() if hasattr(tok, "compile") else tok


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def summarize_tokenizer(name, family, vocab_size, encode_fn, decode_piece_fn, en_sents, az_sents):
    en_counts = [len(encode_fn(s)) for s in en_sents]
    az_counts = [len(encode_fn(s)) for s in az_sents]
    ratios = [az / en for en, az in zip(en_counts, az_counts)]
    ratios_sorted = sorted(ratios)

    en_words = [len(s.split()) for s in en_sents]
    az_words = [len(s.split()) for s in az_sents]

    total_en = sum(en_counts)
    total_az = sum(az_counts)
    corpus_ratio = total_az / total_en

    min_idx = min(range(len(ratios)), key=lambda i: ratios[i])
    max_idx = max(range(len(ratios)), key=lambda i: ratios[i])
    med_val = statistics.median(ratios)
    med_idx = min(range(len(ratios)), key=lambda i: abs(ratios[i] - med_val))

    # Example morphological split on representative Azerbaijani words
    sample_words = [
        "Azərbaycan",
        "universitetlərimizdə",
        "məlumatlandırılması",
        "təhsil",
        "iqtisadiyyat",
        "əməkdaşlıq",
    ]
    word_splits = {}
    for w in sample_words:
        ids = encode_fn(w)
        pieces = [decode_piece_fn(i) for i in ids]
        word_splits[w] = {"count": len(ids), "pieces": pieces}

    return {
        "name": name,
        "family": family,
        "vocab_size": vocab_size,
        "total_en_tokens": total_en,
        "total_az_tokens": total_az,
        "corpus_ratio": round(corpus_ratio, 4),
        "mean_en_tokens": round(statistics.mean(en_counts), 2),
        "mean_az_tokens": round(statistics.mean(az_counts), 2),
        "median_en_tokens": round(statistics.median(en_counts), 2),
        "median_az_tokens": round(statistics.median(az_counts), 2),
        "mean_sentence_ratio": round(statistics.mean(ratios), 4),
        "median_sentence_ratio": round(med_val, 4),
        "sd_sentence_ratio": round(statistics.stdev(ratios), 4),
        "min_ratio": round(ratios_sorted[0], 4),
        "p05_ratio": round(percentile(ratios_sorted, 5), 4),
        "p25_ratio": round(percentile(ratios_sorted, 25), 4),
        "p75_ratio": round(percentile(ratios_sorted, 75), 4),
        "p95_ratio": round(percentile(ratios_sorted, 95), 4),
        "max_ratio": round(ratios_sorted[-1], 4),
        "en_fertility_tokens_per_word": round(total_en / sum(en_words), 4),
        "az_fertility_tokens_per_word": round(total_az / sum(az_words), 4),
        "pct_sentences_az_more_tokens": round(
            100.0 * sum(1 for r in ratios if r > 1.0) / len(ratios), 2
        ),
        "examples": {
            "min": {
                "idx": min_idx,
                "en": en_sents[min_idx],
                "az": az_sents[min_idx],
                "en_tokens": en_counts[min_idx],
                "az_tokens": az_counts[min_idx],
                "ratio": round(ratios[min_idx], 3),
            },
            "median": {
                "idx": med_idx,
                "en": en_sents[med_idx],
                "az": az_sents[med_idx],
                "en_tokens": en_counts[med_idx],
                "az_tokens": az_counts[med_idx],
                "ratio": round(ratios[med_idx], 3),
            },
            "max": {
                "idx": max_idx,
                "en": en_sents[max_idx],
                "az": az_sents[max_idx],
                "en_tokens": en_counts[max_idx],
                "az_tokens": az_counts[max_idx],
                "ratio": round(ratios[max_idx], 3),
            },
        },
        "word_splits": word_splits,
    }


def main():
    eng_path, azj_path = download_flores200()
    en_sents = [line.strip() for line in eng_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    az_sents = [line.strip() for line in azj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(en_sents) == len(az_sents), f"Length mismatch: {len(en_sents)} vs {len(az_sents)}"

    en_chars = sum(len(s) for s in en_sents)
    az_chars = sum(len(s) for s in az_sents)
    en_words = sum(len(s.split()) for s in en_sents)
    az_words = sum(len(s.split()) for s in az_sents)

    # Count Azerbaijani-specific non-ASCII letters in corpus
    az_special = "əƏğĞıİöÖşŞüÜçÇ"
    az_special_count = sum(sum(1 for ch in s if ch in az_special) for s in az_sents)
    az_letter_count = sum(sum(1 for ch in s if ch.isalpha()) for s in az_sents)

    corpus_info = {
        "dataset": "FLORES-200 (devtest split)",
        "languages": ["eng_Latn", "azj_Latn"],
        "n_pairs": len(en_sents),
        "total_en_chars": en_chars,
        "total_az_chars": az_chars,
        "char_ratio_az_to_en": round(az_chars / en_chars, 4),
        "total_en_words": en_words,
        "total_az_words": az_words,
        "word_ratio_az_to_en": round(az_words / en_words, 4),
        "mean_en_words": round(en_words / len(en_sents), 2),
        "mean_az_words": round(az_words / len(az_sents), 2),
        "az_non_ascii_letter_pct": round(100.0 * az_special_count / az_letter_count, 2),
        "python_version": sys.version.split()[0],
        "tiktoken_version": tiktoken.__version__,
        "tokenizers_version": tokenizers.__version__,
    }

    results = []

    # 1. OpenAI tiktoken encoders
    for enc_name, label in [
        ("r50k_base", "OpenAI r50k_base (GPT-3)"),
        ("cl100k_base", "OpenAI cl100k_base (GPT-3.5 / GPT-4)"),
        ("o200k_base", "OpenAI o200k_base (GPT-4o / GPT-4o-mini)"),
    ]:
        enc = tiktoken.get_encoding(enc_name)
        res = summarize_tokenizer(
            name=label,
            family="Byte-level BPE (tiktoken)",
            vocab_size=enc.n_vocab,
            encode_fn=lambda s, e=enc: e.encode(s, disallowed_special=()),
            decode_piece_fn=lambda i, e=enc: repr(e.decode_single_token_bytes(i).decode("utf-8", errors="replace")),
            en_sents=en_sents,
            az_sents=az_sents,
        )
        results.append(res)
        print(f"Done: {label} -> corpus ratio {res['corpus_ratio']}x")

    # 2. Open-weight Hugging Face tokenizers
    hf_models = [
        ("NousResearch/Meta-Llama-3-8B", "Meta Llama 3 (128k BPE)", "Byte-level BPE"),
        ("Qwen/Qwen2.5-7B-Instruct", "Alibaba Qwen2.5 (152k BPE)", "Byte-level BPE"),
        ("xlm-roberta-base", "XLM-RoBERTa (250k SentencePiece)", "SentencePiece Unigram"),
    ]
    for repo_id, label, family in hf_models:
        try:
            tok = load_hf_tokenizer(repo_id)
            res = summarize_tokenizer(
                name=label,
                family=family,
                vocab_size=tok.get_vocab_size(),
                encode_fn=lambda s, t=tok: t.encode(s, add_special_tokens=False).ids,
                decode_piece_fn=lambda i, t=tok: repr(t.id_to_token(i)),
                en_sents=en_sents,
                az_sents=az_sents,
            )
            results.append(res)
            print(f"Done: {label} -> corpus ratio {res['corpus_ratio']}x")
        except Exception as exc:
            print(f"Failed to load {repo_id}: {exc}")

    # 3. API Cost scenarios for 1,000,000 requests
    # Pricing reference (USD per 1M tokens):
    # - GPT-4o (o200k_base): $2.50 input / $10.00 output
    # - GPT-4o-mini (o200k_base): $0.15 input / $0.60 output
    # - GPT-4 Turbo (cl100k_base): $10.00 input / $30.00 output
    by_name = {r["name"]: r for r in results}
    o200k = by_name["OpenAI o200k_base (GPT-4o / GPT-4o-mini)"]
    cl100k = by_name["OpenAI cl100k_base (GPT-3.5 / GPT-4)"]

    def calc_costs(tok_res, model_name, in_price, out_price):
        # Scenario 1: Single-sentence input-only (mean FLORES-200 sentence)
        en_in_s1 = tok_res["mean_en_tokens"]  # tokens/req -> * 1M reqs / 1M = mean_en_tokens * price
        az_in_s1 = tok_res["mean_az_tokens"]
        cost_en_s1 = en_in_s1 * in_price
        cost_az_s1 = az_in_s1 * in_price

        # Scenario 2: Standard API interaction (500 EN tokens input + 250 EN tokens output; AZ scaled by corpus_ratio)
        ratio = tok_res["corpus_ratio"]
        en_in_s2, en_out_s2 = 500.0, 250.0
        az_in_s2, az_out_s2 = 500.0 * ratio, 250.0 * ratio
        cost_en_s2 = en_in_s2 * in_price + en_out_s2 * out_price
        cost_az_s2 = az_in_s2 * in_price + az_out_s2 * out_price

        return {
            "model": model_name,
            "tokenizer": tok_res["name"],
            "input_price_per_1m": in_price,
            "output_price_per_1m": out_price,
            "corpus_ratio": ratio,
            "scenario_1_sentence_input_only": {
                "en_tokens_per_req": en_in_s1,
                "az_tokens_per_req": az_in_s1,
                "en_cost_1m_reqs_usd": round(cost_en_s1, 2),
                "az_cost_1m_reqs_usd": round(cost_az_s1, 2),
                "extra_cost_usd": round(cost_az_s1 - cost_en_s1, 2),
            },
            "scenario_2_500in_250out_en_equiv": {
                "en_in_tokens": en_in_s2,
                "en_out_tokens": en_out_s2,
                "az_in_tokens": round(az_in_s2, 1),
                "az_out_tokens": round(az_out_s2, 1),
                "en_cost_1m_reqs_usd": round(cost_en_s2, 2),
                "az_cost_1m_reqs_usd": round(cost_az_s2, 2),
                "extra_cost_usd": round(cost_az_s2 - cost_en_s2, 2),
            },
        }

    cost_analysis = [
        calc_costs(o200k, "GPT-4o", 2.50, 10.00),
        calc_costs(o200k, "GPT-4o-mini", 0.15, 0.60),
        calc_costs(cl100k, "GPT-4 Turbo", 10.00, 30.00),
    ]

    output = {
        "corpus": corpus_info,
        "tokenizers": results,
        "cost_analysis": cost_analysis,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved results.json successfully.")


if __name__ == "__main__":
    main()
