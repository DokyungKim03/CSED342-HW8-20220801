import unittest
from bpe_tokenizer import train_bpe, encode_bytes, decode_bytes

class TokenizerTests(unittest.TestCase):
    def test_roundtrip(self):
        raw = ('hello hello world! ' * 20 + '\n\uac00 caf\u00e9').encode() + bytes(range(256))
        tok = train_bpe(raw, 270)
        self.assertEqual(tok, train_bpe(raw, 270))
        self.assertEqual(decode_bytes(encode_bytes(raw, tok), tok), raw)
        unseen = '\U0001f600 new text'.encode()
        self.assertEqual(decode_bytes(encode_bytes(unseen, tok), tok), unseen)
