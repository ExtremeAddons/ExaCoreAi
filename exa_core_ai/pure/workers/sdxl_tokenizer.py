#   #
#    This program is free software; you can redistribute it and/or
#    modify it under the terms of the GNU General Public License
#    as published by the Free Software Foundation; either version
#    of the License, or (at your option) any later version.
#   #
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#   #
#    You should have received a copy of the GNU General Public License
#    along with this program; if not, write to the Free Software Foundation,
#    Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
#   #
#   Copyright 2019-2026(C) Andrea Donati

_TREE_DESC = "sdxl_tokenizer: tokenizer CLIP BPE in puro Python (vocab.json + merges.txt), padding 77, pad id configurabile (EOS 49407 / 0)."

"""Tokenizer CLIP BPE puro Python per i text encoder SDXL ONNX (zero transformers).

Replica la tokenizzazione di transformers.CLIPTokenizer usata da build_sdxl_prompts.py:
clean + whitespace normalize + lowercase, split con il pattern CLIP, byte-encoder
GPT-2, BPE con ranks di merges.txt, BOS/EOS (49406/49407), troncamento a 77
(prima della specializzazione: BOS + 75 token + EOS) e padding con pad_id
(tokenizer/: EOS 49407; tokenizer_2/: id 0).
"""

import html
import json
import os
import re

_PAT = re.compile(
    r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|[^\s\w]+",
    re.IGNORECASE,
)


def bytes_to_unicode():
    """GPT-2 byte <-> unicode mapping (identico a transformers CLIPTokenizer)."""
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = list(bs)
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    return dict(zip(bs, [chr(n) for n in cs]))


def _get_pairs(word):
    pairs = set()
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


def _basic_clean(text):
    text = html.unescape(html.unescape(text))
    return text.strip()


def _whitespace_clean(text):
    return re.sub(r'\s+', ' ', text).strip()


class ClipBpeTokenizer:
    """Pure-Python CLIP tokenizer loaded from vocab.json + merges.txt."""

    def __init__(self, tokenizer_dir, pad_id=49407, max_length=77):
        vocab_path = os.path.join(tokenizer_dir, 'vocab.json')
        merges_path = os.path.join(tokenizer_dir, 'merges.txt')
        with open(vocab_path, 'r', encoding='utf-8') as fp:
            self.encoder = json.load(fp)
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.bpe_ranks = self._load_merges(merges_path)
        self.cache = {}
        self.bos_token_id = int(self.encoder['<|startoftext|>'])
        self.eos_token_id = int(self.encoder['<|endoftext|>'])
        self.pad_id = int(pad_id)
        self.max_length = int(max_length)

    @staticmethod
    def _load_merges(path):
        with open(path, 'r', encoding='utf-8') as fp:
            lines = fp.read().splitlines()
        merges = lines[1:] if lines and lines[0].startswith('#version') else lines
        ranks = {}
        for i, line in enumerate(merges):
            if not line or line.startswith('#version'):
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            ranks[(parts[0], parts[1])] = i
        return ranks

    def _bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + '</w>',)
        if len(word) <= 1:
            return word[0]
        pairs = _get_pairs(word)
        while pairs:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float('inf')))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        result = ' '.join(word)
        self.cache[token] = result
        return result

    def tokenize(self, text):
        """CLIP tokenize: returns BPE token strings."""
        text = _whitespace_clean(_basic_clean(str(text))).lower()
        bpe_tokens = []
        for token in _PAT.findall(text):
            byte_encoded = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
            bpe_tokens.extend(self._bpe(byte_encoded).split(' '))
        return bpe_tokens

    def encode(self, text, max_length=None):
        """Tokenize + BOS/EOS + truncation + padding -> np-less list-of-lists [ [ids...] ]."""
        max_len = int(max_length or self.max_length)
        bpe_tokens = self.tokenize(text)
        ids = [self.encoder[t] for t in bpe_tokens if t]
        # Truncation prima dei token speciali (come transformers prepare_for_model):
        # resta spazio per BOS + EOS, quindi EOS chiude sempre la sequenza.
        max_content = max(0, max_len - 2)
        if len(ids) > max_content:
            ids = ids[:max_content]
        ids = [self.bos_token_id] + ids + [self.eos_token_id]
        if len(ids) < max_len:
            ids = ids + [self.pad_id] * (max_len - len(ids))
        return [ids]
