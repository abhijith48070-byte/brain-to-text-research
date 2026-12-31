"""CMU pronunciation mapping and lexicon decoding for the BIT output."""
import numpy as np
import cmudict
from wordfreq import top_n_list, zipf_frequency

PHONES = "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
BOUND = len(PHONES)
BLANK = BOUND + 1
PHONE_IDS = {phone: index for index, phone in enumerate(PHONES)}


def pronunciations():
    result = {}
    for word, variants in cmudict.dict().items():
        for variant in variants:
            phones = [phone.rstrip("012") for phone in variant]
            if phones and all(phone in PHONE_IDS for phone in phones):
                result.setdefault(word, []).append(tuple(PHONE_IDS[p] for p in phones))
    return result


def encode(text, lexicon):
    tokens = []
    for word in text.split():
        if word not in lexicon:
            return None
        if tokens:
            tokens.append(BOUND)
        tokens.extend(lexicon[word][0])
    return tokens


def collapse(logp, lengths):
    paths = logp.argmax(-1).T.cpu().numpy()
    output = []
    for path, length in zip(paths, lengths):
        previous, tokens = -1, []
        for token in path[:int(length)]:
            if token != previous and token != BLANK:
                tokens.append(int(token))
            previous = token
        output.append(tokens)
    return output


def build_trie(lexicon, vocabulary_size=75000):
    root = {}
    for word in top_n_list("en", vocabulary_size):
        if word not in lexicon:
            continue
        frequency = zipf_frequency(word, "en")
        for sequence in lexicon[word][:2]:
            node = root
            for phone in sequence:
                node = node.setdefault(phone, {})
            node.setdefault("end", []).append((word, frequency))

    def sort_ends(node):
        if "end" in node:
            node["end"] = sorted(node["end"], key=lambda item: -item[1])[:3]
        for key, child in node.items():
            if key != "end":
                sort_ends(child)

    sort_ends(root)
    return root


def lexicon_decode(logp, trie, words, pairs, beam_size=24, top_k=8, nbest=1):
    negative = -float("inf")
    beams = {((), ""): (0., negative, trie)}

    def prior(word, frequency, previous):
        general = (frequency - 4.5) * np.log(10)
        count = words.get(previous, 0) if previous != "<s>" else sum(
            value for key, value in pairs.items() if key.startswith("<s> "))
        pair = pairs.get(previous + " " + word, 0)
        return .25 * general + (.15 * np.log1p(pair) if count and pair else 0.)

    for frame in logp:
        top = np.argsort(frame[:BLANK])[-top_k:]
        next_beams = {}

        def add(key, node, blank=negative, nonblank=negative):
            old_blank, old_nonblank, _ = next_beams.get(key, (negative, negative, node))
            next_beams[key] = (np.logaddexp(old_blank, blank),
                               np.logaddexp(old_nonblank, nonblank), node)

        for (done, partial), (blank, nonblank, node) in beams.items():
            total = np.logaddexp(blank, nonblank)
            add((done, partial), node, blank=total + frame[BLANK])
            last = ord(partial[-1]) - 33 if partial else (BOUND if done else -1)
            for token in top:
                token = int(token)
                if token == last:
                    add((done, partial), node, nonblank=nonblank + frame[token])
                base = blank if token == last else total
                if not np.isfinite(base):
                    continue
                if token == BOUND:
                    for word, frequency in node.get("end", []):
                        previous = done[-1] if done else "<s>"
                        score = base + frame[token] + prior(word, frequency, previous)
                        add((done + (word,), ""), trie, nonblank=score)
                elif token in node:
                    prefix = partial + chr(33 + token)
                    add((done, prefix), node[token], nonblank=base + frame[token])
        if not next_beams:
            return [] if nbest > 1 else ""
        beams = dict(sorted(next_beams.items(),
                            key=lambda item: np.logaddexp(item[1][0], item[1][1]),
                            reverse=True)[:beam_size])

    finals = []
    for (done, partial), (blank, nonblank, node) in beams.items():
        score = np.logaddexp(blank, nonblank)
        if partial:
            for word, frequency in node.get("end", []):
                previous = done[-1] if done else "<s>"
                finals.append((score + prior(word, frequency, previous), done + (word,)))
        elif done:
            finals.append((score, done))
    if nbest > 1:
        unique = {}
        for score, tokens in finals:
            text = " ".join(tokens)
            unique[text] = max(float(score), unique.get(text, negative))
        return [{"text": text, "score": score} for text, score in
                sorted(unique.items(), key=lambda item: item[1], reverse=True)[:nbest]]
    return " ".join(max(finals, key=lambda item: item[0])[1]) if finals else ""
