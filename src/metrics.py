import re

PUNCTUATION = r".,:;!?()\-/"
_SPACES_AROUND_PUNCT = re.compile(rf"\s*([{PUNCTUATION}])\s*")
_SPACES = re.compile(r"\s+")

# Labels over 20 chars are too rare for their own group
LENGTH_GROUPS = [(1, 5), (6, 10), (11, 1000)]


#Levenshtein distance between two sequences
def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))

    for i, ca in enumerate(a, 1):
        cur = [i]

        for j, cb in enumerate(b, 1):
            if ca == cb:
                cost = 0
            else:
                cost = 1

            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))

        prev = cur

    return prev[-1]


# Removes spaces next to punctuation and collapses repeated spaces.
def normalize_spacing(text):
    text = _SPACES_AROUND_PUNCT.sub(r"\1", text)
    return _SPACES.sub(" ", text).strip()


def cer(preds, refs):
    total = 0
    edits = 0

    for p, r in zip(preds, refs):
        total += len(r)
        edits += edit_distance(p, r)

    return edits / max(total, 1)


def wer(preds, refs):
    total = 0
    edits = 0

    for p, r in zip(preds, refs):
        total += len(r.split())
        edits += edit_distance(p.split(), r.split())

    return edits / max(total, 1)


def accuracy(preds, refs):
    correct = 0

    for p, r in zip(preds, refs):
        if p == r:
            correct += 1

    return correct / max(len(refs), 1)


def all_metrics(preds, refs):
    norm_p = []
    norm_r = []

    for p, r in zip(preds, refs):
        norm_p.append(normalize_spacing(p))
        norm_r.append(normalize_spacing(r))

    return {
        "cer": cer(preds, refs),
        "wer": wer(preds, refs),
        "acc": accuracy(preds, refs),
        "cer_norm": cer(norm_p, norm_r),
        "wer_norm": wer(norm_p, norm_r),
        "acc_norm": accuracy(norm_p, norm_r),
    }


# Matches actual labels with predicted ones letter by letter
# And finds every mistake
def edit_ops(ref, pred):
    n = len(ref)
    m = len(pred)

    # d[i][j] = edit distance between the first i letters of ref and the first j of pred
    d = []
    for i in range(n + 1):
        d.append([0] * (m + 1))

    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == pred[j - 1]:
                cost = 0
            else:
                cost = 1

            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)

    # go back from the end of both strings and collect the edits
    ops = []
    i = n
    j = m

    while i > 0 or j > 0:
        # diagonal step: the letters match, or one replaces the other
        diagonal = False
        if i > 0 and j > 0:
            if ref[i - 1] == pred[j - 1]:
                cost = 0
            else:
                cost = 1
            diagonal = d[i][j] == d[i - 1][j - 1] + cost

        if diagonal:
            if cost == 1:
                ops.append(("sub", ref[i - 1], pred[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", pred[j - 1]))
            j -= 1

    return ops


# The most frequent items of a {item: count} dict
def most_common(counts, top):
    return sorted(counts.items(), key=lambda kv: -kv[1])[:top]


#Finds most frequent errors based on edit_ops output
def error_analysis(preds, refs, top=15):
    counts = {"sub": 0, "del": 0, "ins": 0}
    subs = {}
    dels = {}
    inss = {}

    groups = {}
    for g in LENGTH_GROUPS:
        groups[g] = {"edits": 0, "chars": 0, "samples": 0}

    total_chars = 0

    for p, r in zip(preds, refs):
        total_chars += len(r)
        ops = edit_ops(r, p)

        for kind, a, b in ops:
            counts[kind] += 1

            if kind == "sub":
                pair = f"{a}->{b}"
                subs[pair] = subs.get(pair, 0) + 1
            elif kind == "del":
                dels[a] = dels.get(a, 0) + 1
            else:
                inss[b] = inss.get(b, 0) + 1

        for low, high in LENGTH_GROUPS:
            if low <= len(r) <= high:
                g = groups[(low, high)]
                g['edits'] += len(ops)
                g['chars'] += len(r)
                g['samples'] += 1

    total_chars = max(total_chars, 1)

    by_length = {}
    for (low, high), g in groups.items():
        if high >= 1000:
            name = f"{low}+"
        else:
            name = f"{low}-{high}"

        by_length[name] = {"cer": g['edits'] / max(g['chars'], 1), "samples": g['samples']}

    return {
        "sub_rate": counts['sub'] / total_chars,
        "del_rate": counts['del'] / total_chars,
        "ins_rate": counts['ins'] / total_chars,
        "top_substitutions": most_common(subs, top),
        "top_deleted": most_common(dels, top),
        "top_inserted": most_common(inss, top),
        "cer_by_length": by_length,
    }