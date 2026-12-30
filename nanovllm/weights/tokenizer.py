"""Offline byte-level BPE for the Qwen4 tokenizer-compat metadata."""
import codecs
from functools import lru_cache
from heapq import heappop, heappush
import json
from pathlib import Path
import re
from unicodedata import category


def _byte_alphabet():
    # GPT-2 keeps printable bytes and assigns the rest consecutive code points.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    return tuple(chr(b if b in visible else next(extra)) for b in range(256))


_ALPHABET = _byte_alphabet()
_BYTES = {ch: b for b, ch in enumerate(_ALPHABET)}
_CONTRACTION = re.compile(r"'(?:s|t|re|ve|m|ll|d)", re.IGNORECASE)


def _pieces(text):
    """Match the ordered Qwen Split alternatives using Unicode general categories."""
    kinds = [category(ch)[0] for ch in text]
    n = len(text)
    i = 0
    while i < n:
        start = i
        contraction = _CONTRACTION.match(text, i)
        if contraction:
            i = contraction.end()
        elif kinds[i] in "LM" or (i + 1 < n and text[i] not in "\r\n"
                                  and kinds[i] not in "LN" and kinds[i + 1] in "LM"):
            i += 1
            while i < n and kinds[i] in "LM":
                i += 1
        elif kinds[i] == "N":
            i += 1
        elif not text[i].isspace() or (text[i] == " " and i + 1 < n
                                       and not text[i + 1].isspace() and kinds[i + 1] not in "LMN"):
            i += 1
            while i < n and not text[i].isspace() and kinds[i] not in "LMN":
                i += 1
            while i < n and text[i] in "\r\n":
                i += 1
        else:
            newline = None
            while i < n and text[i].isspace():
                i += 1
                if text[i - 1] in "\r\n":
                    newline = i
            if newline is not None:
                i = newline
            elif i < n and i - start > 1:
                i -= 1
        yield text[start:i]


def render_chat(prompt, *, enable_thinking=False, system=None):
    """Render one user turn with the Qwen4 reasoning setting and generation prompt."""
    effort = "high" if enable_thinking else "off"
    header = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
    if system is not None:
        header += f"<|im_start|>system\n{system}<|im_end|>\n"
    suffix = "<think>" if enable_thinking else "<think></think>"
    return f"{header}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{suffix}"


def render_followup(prompt, *, enable_thinking=False):
    """Continue immediately after an assistant's <|im_end|>."""
    suffix = "<think>" if enable_thinking else "<think></think>"
    return f"\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{suffix}"


def render_messages(messages, *, enable_thinking=False):
    """Render a complete text conversation ending in a user turn."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    systems = []
    parts = []
    expected = "user"
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"messages[{i}] must be an object")
        role, content = message.get("role"), message.get("content")
        reasoning = message.get("reasoning_content")
        if role != "assistant" and "reasoning_content" in message:
            raise ValueError(f"messages[{i}].reasoning_content is only allowed for assistant messages")
        if reasoning is not None and not isinstance(reasoning, str):
            raise ValueError(f"messages[{i}].reasoning_content must be a string or null")
        if not isinstance(content, str) or (role != "assistant" and not content):
            raise ValueError(f"messages[{i}].content must be a nonempty string")
        if role == "system" and not parts:
            systems.append(content)
            continue
        if role != expected:
            raise ValueError(f"messages[{i}].role must be {expected} after any initial system messages")
        if role == "assistant":
            if not enable_thinking and not content.strip():
                raise ValueError(f"messages[{i}].content must not be blank when thinking is disabled")
            if not content.strip() and not (reasoning or "").strip():
                raise ValueError(f"messages[{i}] requires content or reasoning_content")
            if enable_thinking:
                if reasoning is not None:
                    if "</think>" in content or "</think>" in reasoning:
                        raise ValueError(f"messages[{i}] has a duplicate </think> boundary")
                    content = reasoning + "</think>" + content
                elif "</think>" in content:
                    content = content.removeprefix("<think>")
                else:
                    content = "</think>" + content
            parts.append(content + "<|im_end|>")
            expected = "user"
            continue
        if not parts:
            system = "<|im_end|>\n<|im_start|>system\n".join(systems) if systems else None
            parts.append(render_chat(content, system=system, enable_thinking=enable_thinking))
        else:
            parts.append(render_followup(content, enable_thinking=enable_thinking))
        expected = "assistant"
    if expected != "assistant":
        raise ValueError("messages must end with a user turn")
    return "".join(parts)


class IncrementalUTF8Decoder:
    def __init__(self, tokenizer, *, skip_special_tokens=True):
        self._tokenizer = tokenizer
        self._skip = skip_special_tokens
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._chunks: list[str] = []

    def push(self, token: int) -> str:
        raw = self._tokenizer.token_bytes(token, skip_special_tokens=self._skip)
        return self._decode(raw, final=False)

    def flush(self) -> str:
        return self._decode(b"", final=True)

    def _decode(self, raw, *, final):
        delta = self._decoder.decode(raw, final=final)
        if delta:
            self._chunks.append(delta)
        return delta

    @property
    def pending_chars(self):
        # Finalizing a buffered invalid prefix (e.g. ED A0) can yield more
        # than one replacement character. Inspect it without consuming it.
        return len(self._decoder.getstate()[0].decode("utf-8", errors="replace"))

    def text(self) -> str:
        return "".join(self._chunks)

    def reset(self):
        self._decoder.reset()
        self._chunks.clear()


class _PrefixDecoder:
    """Full-prefix reference path and adapter for decode-only tokenizers."""
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self.reset()

    def reset(self):
        self._ids = []
        self._text = ""
        self.pending_chars = 0

    def _literal_replacement(self):
        # Round-trip the whole suffix: U+FFFD can share a token with
        # whitespace or another replacement character.
        encode = getattr(self._tokenizer, "encode", None)
        if not callable(encode):
            return False
        for k in range(1, min(4, len(self._ids)) + 1):
            tail = self._ids[-k:]
            try:
                piece = self._tokenizer.decode(tail, skip_special_tokens=True)
                if piece.endswith("\ufffd") and list(encode(piece)) == tail:
                    return True
            except (ValueError, KeyError, NotImplementedError):
                continue
        return False

    def push(self, token):
        self._ids.append(token)
        token_bytes = getattr(self._tokenizer, "token_bytes", None)
        if callable(token_bytes):
            raw = b"".join(token_bytes(i, skip_special_tokens=True) for i in self._ids)
            text, consumed = codecs.utf_8_decode(raw, "replace", False)
            self.pending_chars = len(raw[consumed:].decode("utf-8", errors="replace"))
        else:
            full = self._tokenizer.decode(self._ids, skip_special_tokens=True)
            # Never retract a confirmed character when a skipped special
            # token leaves the decoded prefix unchanged.
            if full.endswith("\ufffd") and full != self._text and not self._literal_replacement():
                text = full[:-1]
            else:
                text = full
            self.pending_chars = len(full) - len(text)
        return self._update(text)

    def _update(self, text):
        delta = text[len(self._text):]
        self._text = text
        return delta

    def flush(self):
        return self._update(self._tokenizer.decode(self._ids, skip_special_tokens=True))

    def text(self):
        return self._text


def streaming_decoder(tokenizer, *, incremental_decode=True):
    if not isinstance(incremental_decode, bool):
        raise TypeError("incremental_decode must be a bool")
    factory = getattr(tokenizer, "incremental_decoder", None)
    if incremental_decode and callable(factory):
        return factory(skip_special_tokens=True)
    return _PrefixDecoder(tokenizer)


class Qwen4Tokenizer:
    eos_token_ids = (248046, 248044)
    render_chat = staticmethod(render_chat)
    render_followup = staticmethod(render_followup)
    render_messages = staticmethod(render_messages)

    @classmethod
    def from_dir(cls, config_dir):
        root = Path(config_dir)
        path = root / "tokenizer-compat" / "tokenizer.json"
        if not path.is_file():
            path = root / "tokenizer.json"
        generation = json.loads((root / "generation_config.json").read_bytes())
        if generation.get("eos_token_id") != list(cls.eos_token_ids):
            raise ValueError(f"Expected Qwen4 EOS IDs {cls.eos_token_ids}")
        data = json.loads(path.read_bytes())
        return cls(data["model"], data["added_tokens"])

    def __init__(self, model, added_tokens):
        self.vocab = model["vocab"]
        self._ranks = {}
        for rank, merge in enumerate(model["merges"]):
            left, right = merge.split(" ") if isinstance(merge, str) else merge
            self._ranks[left, right] = rank
        self._decoder = {index: token for token, index in self.vocab.items()}
        self._token_bytes_cache: dict[int, bytes] = {}
        self._added = {item["content"]: item["id"] for item in added_tokens}
        self._special = {item["id"] for item in added_tokens if item["special"]}
        self._decoder.update({index: token for token, index in self._added.items()})
        if not self._special.issuperset(self.eos_token_ids):
            raise ValueError("Missing Qwen4 EOS tokens")
        markers = sorted(self._added, key=len, reverse=True)
        self._markers = re.compile("(" + "|".join(map(re.escape, markers)) + ")")
        self._cached_bpe = lru_cache(maxsize=8192)(self._bpe)

    def _bpe(self, piece):
        symbols = [_ALPHABET[b] for b in piece.encode("utf-8")]
        # Original offsets break ties left-to-right. Only neighbors of a merge change.
        prev = list(range(-1, len(symbols) - 1))
        following = list(range(1, len(symbols) + 1))
        pending = []

        def enqueue(i):
            if i < 0 or following[i] == len(symbols):
                return
            pair = symbols[i], symbols[following[i]]
            rank = self._ranks.get(pair)
            if rank is not None:
                heappush(pending, (rank, i, pair))

        for i in range(len(symbols) - 1):
            enqueue(i)
        while pending:
            _, i, pair = heappop(pending)
            j = following[i]
            if j == len(symbols) or (symbols[i], symbols[j]) != pair:
                continue
            symbols[i] += symbols[j]
            symbols[j] = None
            following[i] = following[j]
            if following[i] < len(symbols):
                prev[following[i]] = i
            enqueue(prev[i])
            enqueue(i)
        return tuple(self.vocab[symbol] for symbol in symbols if symbol is not None)

    def encode(self, text):
        ids = []
        for part in self._markers.split(text):
            if part in self._added:
                ids.append(self._added[part])
            else:
                for piece in _pieces(part):
                    ids.extend(self._cached_bpe(piece))
        return ids

    def token_bytes(self, index: int, *, skip_special_tokens: bool = False) -> bytes:
        if skip_special_tokens and index in self._special:
            return b""
        raw = self._token_bytes_cache.get(index)
        if raw is None:
            token = self._decoder.get(index)
            if token is None:
                raise ValueError(f"Unknown token ID {index}")
            raw = bytes(_BYTES[ch] for ch in token)
            self._token_bytes_cache[index] = raw
        return raw

    def incremental_decoder(self, *, skip_special_tokens: bool = True) -> IncrementalUTF8Decoder:
        return IncrementalUTF8Decoder(self, skip_special_tokens=skip_special_tokens)

    def decode(self, token_ids, skip_special_tokens=False):
        raw = b"".join(self.token_bytes(i, skip_special_tokens=skip_special_tokens)
                       for i in token_ids)
        return raw.decode("utf-8", errors="replace")
