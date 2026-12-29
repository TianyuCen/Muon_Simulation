"""Report normalization and the independent GPT-2 subword tokenizer."""

import re
from collections import Counter


# Keep the original Chen character range (colon through left bracket).
_PUNCTUATION = re.compile(r'[.,?;*!%^&_+():-\[\]{}]')


class TokenizerChen:
    """Learn words from the training records only. ID zero marks both boundaries."""

    def __init__(self, train_records, threshold=10):
        counts = Counter()
        for record in train_records:
            counts.update(self.clean_report(record["report"]).split())
        words = sorted([word for word, n in counts.items() if n >= threshold] + ["<unk>"])
        self.token2idx = {word: i for i, word in enumerate(words, start=1)}
        self.idx2token = {i: word for word, i in self.token2idx.items()}

    @staticmethod
    def clean_report(report):
        report = report.replace("\n", " ")
        # Fixed pass counts and the order of the replacements match the source.
        for pair, single, passes in (("__", "_", 7), ("  ", " ", 6), ("..", ".", 8)):
            for _ in range(passes):
                report = report.replace(pair, single)
        report = report.replace("1. ", "")
        for prefix in (". ", " "):
            for number in range(2, 6):
                report = report.replace(f"{prefix}{number}. ", ". ")

        sentences = []
        for sentence in report.strip().lower().split(". "):
            sentence = (
                sentence.replace('"', "").replace("/", "").replace("\\", "")
                .replace("'", "").strip().lower()
            )
            # The original cleaner retains empty strings between sentence breaks.
            sentences.append(_PUNCTUATION.sub("", sentence))
        return " . ".join(sentences) + " ."

    def __call__(self, report):
        words = self.clean_report(report).split()
        unknown = self.token2idx["<unk>"]
        return [0] + [self.token2idx.get(word, unknown) for word in words] + [0]

    def decode(self, ids):
        words = []
        for index in ids:
            if index == 0:
                break
            words.append(self.idx2token[index])
        return " ".join(words)


def load_tokenizer(path):
    """Load only local GPT-2 files. Retain the checkpoint's original EOS."""
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(path, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("The GPT-2 tokenizer needs an EOS token.")
    tokenizer.add_special_tokens({"bos_token": "[BOS]", "pad_token": "[PAD]"})
    tokenizer.padding_side = "right"
    return tokenizer
