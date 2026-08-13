"""
create_word_set.py
==================
Helper script: build a proxy word_set.json from LibriSpeech text files.

This approximates the vocabulary the VCASR model was actually trained on
(the exact word_set.json requires access to the original binary training
data at data/binary/total_mix_english/word_set.json).

Usage:
    python create_word_set.py ^
        --librispeech_dir data/raw/LibriSpeech/dev-clean ^
        --output data/eval/word_set.json ^
        --vocab_size 1000

The output is a JSON list of the top-N most frequent words, matching the
format expected by TokenTextEncoder in utils/text_encoder.py.
"""

import argparse
import glob
import json
import os
from collections import Counter


def build_word_set(librispeech_dir, vocab_size=1000, output_path=None):
    """
    Scan all *.trans.txt files under librispeech_dir, collect word frequencies,
    and return the top vocab_size words as a list.
    """
    counter = Counter()

    trans_files = glob.glob(
        os.path.join(librispeech_dir, '**', '*.trans.txt'), recursive=True)

    if not trans_files:
        # Also try direct .txt files (e.g. if user points at a single chapter)
        trans_files = glob.glob(os.path.join(librispeech_dir, '*.trans.txt'))

    if not trans_files:
        raise FileNotFoundError(
            f"No *.trans.txt files found under {librispeech_dir}\n"
            f"Make sure --librispeech_dir points to a LibriSpeech split, e.g.:\n"
            f"  data/raw/LibriSpeech/dev-clean\n"
            f"  data/raw/LibriSpeech/train-clean-100"
        )

    print(f"  Scanning {len(trans_files)} transcript files...")

    for trans_file in trans_files:
        with open(trans_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split(None, 1)
                if len(parts) < 2:
                    continue
                # Transcript is already uppercase in LibriSpeech
                words = parts[1].strip().lower().split()
                counter.update(words)

    total_words = sum(counter.values())
    top_words   = [w for w, _ in counter.most_common(vocab_size)]
    covered     = sum(counter[w] for w in top_words)
    coverage    = covered / total_words * 100 if total_words else 0.0

    print(f"  Total unique words : {len(counter)}")
    print(f"  Total word tokens  : {total_words}")
    print(f"  Vocabulary size    : {len(top_words)} (requested {vocab_size})")
    print(f"  Token coverage     : {coverage:.1f}% of all occurrences")
    print(f"  Top-10 words       : {top_words[:10]}")

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(top_words, f, indent=2, ensure_ascii=False)
        print(f"  word_set.json saved: {output_path}")

    return top_words


def main():
    p = argparse.ArgumentParser(
        description='Build word_set.json from LibriSpeech transcript files')
    p.add_argument('--librispeech_dir', required=True,
                   help='Root of a LibriSpeech split (e.g. data/raw/LibriSpeech/dev-clean)')
    p.add_argument('--output', default='data/eval/word_set.json',
                   help='Output path for word_set.json (default: data/eval/word_set.json)')
    p.add_argument('--vocab_size', type=int, default=1000,
                   help='Number of words in the vocabulary (default: 1000, matches config.yaml)')
    args = p.parse_args()

    print(f"\n{'='*60}")
    print(f"Building word_set.json")
    print(f"{'='*60}")
    print(f"  Source : {args.librispeech_dir}")
    print(f"  Output : {args.output}")
    print(f"  Size   : {args.vocab_size} words")

    build_word_set(args.librispeech_dir, args.vocab_size, args.output)

    print(f"\n  Done. Use this file with:")
    print(f"    python test_asr_and_cosine.py --word_set {args.output} ...")
    print()


if __name__ == '__main__':
    main()
