import unittest

import tokenizers
from tokenizers import SentencePieceBPETokenizer


class TokenizerApiTests(unittest.TestCase):
    def test_tokenizers_stays_on_trainable_0x_api(self):
        major = int(tokenizers.__version__.split(".", 1)[0])
        self.assertLess(
            major,
            1,
            "tokenizers 1.x removed SentencePieceBPETokenizer and training; pin tokenizers<1",
        )

    def test_sentencepiece_bpe_tokenizer_trains_and_encodes(self):
        tokenizer = SentencePieceBPETokenizer()
        texts = [
            "Gradient descent trains neural networks from data.",
            "Transformers use attention to process token sequences.",
            "The tokenizer must keep special tokens for padding.",
        ] * 40
        tokenizer.train_from_iterator(
            texts,
            vocab_size=80,
            min_frequency=1,
            special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
        )

        self.assertGreater(tokenizer.get_vocab_size(), 0)
        self.assertEqual(tokenizer.token_to_id("<pad>"), 0)
        encoded = tokenizer.encode("gradient descent")
        self.assertTrue(encoded.tokens)
        self.assertTrue(encoded.ids)


if __name__ == "__main__":
    unittest.main()
