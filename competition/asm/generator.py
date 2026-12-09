"""Seeded C-function items for the assembly task: a C reference, its prompt, hidden tests and their expected output.

Each item is one C function `target` drawn from a family template with random structure and constants. A Python
model of the same function gives the expected output of every test, so a checker needs no compiler for the
reference: it links the model's assembly against `harness` (which prints one line per test) and compares stdout
with `expected`. Train splits never draw HELD_OUT_FAMILIES; every (split, seed) gives fresh items.
"""

import hashlib
import random
import re
from collections.abc import Callable
from typing import NamedTuple

SEEN_FAMILIES = ("arith", "loop", "reduce", "map", "bits", "branch", "search")
HELD_OUT_FAMILIES = ("string", "struct", "recursion")
FAMILIES = SEEN_FAMILIES + HELD_OUT_FAMILIES  # the eval roster: its order fixes every eval seed
SPLITS = ("train", "dev", "eval")
EVAL_SEED_STRIDE = 100_000  # sets N and N + 1 share no index while items per set stay below it
DEV_SETS = (3,)  # dev items decide everything before final scoring, base numbers included
FINAL_SETS = (7, 8, 9)  # read once, at final scoring
SET_PER_FAMILY = 25
HOLDOUT_TEMPLATE_MODULUS = 5  # the template-holdout ablation keeps templates whose key is 0 modulo this out of train
HOLDOUT_FAMILIES = ("map", "search", "reduce", "loop")  # families whose eval items all share a train template
FIRST_POST_HOC_SET = 13  # sets 10 to 12 belong to the template holdout; a post-hoc ablation reads sets from here on
TESTS_PER_ITEM = 12
NAME = "target"
LONG_MIN, LONG_MAX = -(2**63), 2**63 - 1
INT_MIN, INT_MAX = -(2**31), 2**31 - 1

INSTRUCTIONS = (
    "Write x86-64 assembly for Linux (GNU as, AT&T syntax, System V AMD64 ABI) that implements the C function "
    f"below. Define a global function `{NAME}` with exactly the same behaviour for every input. It must not call "
    "any other function or library routine (it may call itself) and must not use system calls. "
    "Answer with only the assembly, in one ```asm code block."
)


class Param(NamedTuple):
    """One argument: `kind` says how the harness passes it (scalar, arr, out, str, mstr, struct, sarr)."""

    ctype: str
    name: str
    kind: str = "scalar"


class Func(NamedTuple):
    """A family's draw: C signature parts and body, a Python model and a test-argument sampler."""

    ret: str
    params: tuple
    body: str
    model: Callable  # model(*args) -> (return value or None, list of mutated outputs)
    sample: Callable  # sample(rng) -> one tuple of arguments
    decls: str = ""  # type definitions the signature needs
    fields: tuple = ()  # (ctype, name) of the struct, for the harness


def _checked(value, lo=LONG_MIN, hi=LONG_MAX):
    if not lo <= value <= hi:
        raise OverflowError(value)
    return value


def _cdiv(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _cmod(a, b):
    return a - b * _cdiv(a, b)


def _ints(rng, n, lo, hi):
    return [rng.randint(lo, hi) for _ in range(n)]


# --- arith: one long expression over two or three longs ---


def _expr(rng, names, depth):
    if depth == 0 or rng.random() < 0.25:
        if rng.random() < 0.7:
            return ("var", rng.choice(names))
        return ("const", rng.choice([c for c in range(-20, 21) if c]))
    op = rng.choice(["+", "-", "*", "*", "/", "%", "?"])
    if op in "/%":
        return (op, _expr(rng, names, depth - 1), ("const", rng.randint(2, 9)))
    if op == "?":
        return (
            "?",
            rng.choice(["<", ">", "<=", "=="]),
            rng.choice(names),
            rng.choice(names),
            _expr(rng, names, depth - 1),
            _expr(rng, names, depth - 1),
        )
    return (op, _expr(rng, names, depth - 1), _expr(rng, names, depth - 1))


def _render(node):
    kind = node[0]
    if kind == "var":
        return node[1]
    if kind == "const":
        return str(node[1]) if node[1] >= 0 else f"({node[1]})"
    if kind == "?":
        _, cmp, a, b, x, y = node
        return f"({a} {cmp} {b} ? {_render(x)} : {_render(y)})"
    return f"({_render(node[1])} {kind} {_render(node[2])})"


_CMP = {"<": lambda a, b: a < b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b, "==": lambda a, b: a == b}


def _evaluate(node, env):
    kind = node[0]
    if kind == "var":
        return env[node[1]]
    if kind == "const":
        return node[1]
    if kind == "?":
        _, cmp, a, b, x, y = node
        return _evaluate(x if _CMP[cmp](env[a], env[b]) else y, env)
    a, b = _evaluate(node[1], env), _evaluate(node[2], env)
    if kind == "/":
        return _cdiv(a, b)
    if kind == "%":
        return _cmod(a, b)
    return _checked(a + b if kind == "+" else a - b if kind == "-" else a * b)


def _arith(rng):
    names = ("a", "b", "c")[: rng.randint(2, 3)]
    tree = _expr(rng, names, 3)
    while len(re.findall(r" [-+*/%] |\?", _render(tree))) < 2 or not any(n in _render(tree) for n in names):
        tree = _expr(rng, names, 3)  # two operators at least, so no draw is a bare variable or one sum
    return Func(
        "long",
        tuple(Param("long", n) for n in names),
        f"    return {_render(tree)};\n",
        lambda *args: (_evaluate(tree, dict(zip(names, args, strict=False))), []),
        lambda r: tuple(r.choice([r.randint(-1000, 1000), r.randint(-9, 9)]) for _ in names),
    )


# --- loop: a counted or conditional loop over one int ---


def _loop(rng):
    variant = rng.randrange(4)
    n_param = (Param("int", "n"),)
    sample = lambda r: (r.choice([0, 1, 2, r.randint(0, 120)]),)  # noqa: E731
    if variant == 0:
        init, m, rem, a, b, c = (
            rng.randint(-50, 50),
            rng.randint(2, 7),
            0,
            rng.randint(-9, 9),
            rng.randint(-50, 50),
            rng.randint(1, 30),
        )
        rem = rng.randrange(m)
        body = (
            f"    long acc = {init};\n    for (int i = 0; i < n; i++) {{\n"
            f"        if (i % {m} == {rem})\n            acc += {a}L * i + {b};\n"
            f"        else\n            acc -= {c};\n    }}\n    return acc;\n"
        )
        model = lambda n: (init + sum(a * i + b if i % m == rem else -c for i in range(n)), [])  # noqa: E731
    elif variant == 1:
        p, k, init = rng.randint(100, 100_000), rng.randint(2, 97), 0
        init = rng.randrange(p)

        def model(n):
            acc = init
            for i in range(1, n + 1):
                acc = acc * k % p + i
            return acc, []

        body = (
            f"    long acc = {init};\n    for (int i = 1; i <= n; i++)\n"
            f"        acc = acc * {k} % {p} + i;\n    return acc;\n"
        )
    elif variant == 2:
        mask, cut, w, bias = rng.randint(1, 15), rng.randint(0, 15), rng.randint(1, 9), rng.randint(-20, 20)

        def model(n):
            return sum(w * i * j + bias for i in range(n) for j in range(i) if (i ^ j) & mask == cut & mask), []

        body = (
            f"    long acc = 0;\n    for (int i = 0; i < n; i++)\n        for (int j = 0; j < i; j++)\n"
            f"            if (((i ^ j) & {mask}) == {cut & mask})\n                acc += {w}L * i * j + {bias};\n"
            f"    return acc;\n"
        )
    else:
        p, a, b, limit = rng.randint(50, 5000), rng.randint(2, 50), rng.randint(1, 50), rng.randint(20, 300)
        stop = rng.randrange(p)

        def model(n):
            x, steps = n % p, 0
            while x != stop and steps < limit:
                x, steps = (x * a + b) % p, steps + 1
            return steps, []

        body = (
            f"    long x = n % {p};\n    int steps = 0;\n    while (x != {stop} && steps < {limit}) {{\n"
            f"        x = (x * {a} + {b}) % {p};\n        steps++;\n    }}\n    return steps;\n"
        )
        return Func("int", n_param, body, model, lambda r: (r.randint(0, 100_000),))
    return Func("long", n_param, body, model, sample)


# --- reduce / map / search: int arrays ---

_ARRAY = (Param("const int *", "a", "arr"), Param("int", "n"))


def _array_sample(rng, lo=-1000, hi=1000, sizes=(0, 1, 2, 5, 17, 40)):
    a = _ints(rng, rng.choice(sizes + (rng.randint(0, 40),)), lo, hi)
    return a, len(a)


def _pred(rng):
    t, lo, mask = rng.randint(-500, 500), rng.randint(-600, 300), rng.randint(1, 15)
    hi, bits = lo + rng.randint(50, 600), rng.randint(0, 15) & mask
    return rng.choice(
        [
            (f"a[i] > {t}", lambda v: v > t),
            (f"a[i] < {t}", lambda v: v < t),
            (f"(a[i] & {mask}) == {bits}", lambda v: v & mask == bits),
            (f"(a[i] & {mask}) != {bits}", lambda v: v & mask != bits),
            (f"a[i] >= {lo} && a[i] <= {hi}", lambda v: lo <= v <= hi),
        ]
    )


def _reduce(rng):
    variant = rng.randrange(5)
    text, pred = _pred(rng)
    k, c = rng.choice([v for v in range(-9, 10) if v]), rng.randint(-50, 50)
    loop = "    for (int i = 0; i < n; i++)\n"
    if variant == 0:
        body = f"    long s = 0;\n{loop}        if ({text})\n            s += a[i];\n    return s;\n"
        model = lambda a, n: (sum(v for v in a if pred(v)), [])  # noqa: E731
    elif variant == 1:
        body = f"    int count = 0;\n{loop}        if ({text})\n            count++;\n    return count;\n"
        model = lambda a, n: (sum(1 for v in a if pred(v)), [])  # noqa: E731
    elif variant == 2:
        cmp, init, pick = rng.choice([(">", -(10**9), max), ("<", 10**9, min)])
        body = (
            f"    long best = {init};\n{loop} {{\n        long v = {k}L * a[i] + {c};\n        if (v {cmp} best)\n"
            f"            best = v;\n    }}\n    return best;\n"
        )
        model = lambda a, n: (pick([init] + [k * v + c for v in a]), [])  # noqa: E731
    elif variant == 3:
        body = f"    long s = {c};\n{loop}        s += ({k}L * i + {c}) * a[i];\n    return s;\n"
        model = lambda a, n: (c + sum((k * i + c) * v for i, v in enumerate(a)), [])  # noqa: E731
    else:
        cmp, lag, d = rng.choice([">", "<", "==", "!="]), rng.randint(1, 3), rng.randint(-5, 5)
        body = (
            f"    int count = 0;\n    for (int i = {lag}; i < n; i++)\n        if (a[i] {cmp} a[i - {lag}] + {d})\n"
            f"            count++;\n    return count;\n"
        )
        model = lambda a, n: (sum(1 for i in range(lag, n) if _CMP_ALL[cmp](a[i], a[i - lag] + d)), [])  # noqa: E731
    return Func(
        "long" if variant in (0, 2, 3) else "int",
        _ARRAY,
        body,
        model,
        lambda r: _array_sample(r, -9, 9) if variant == 4 and r.random() < 0.5 else _array_sample(r),
    )


_CMP_ALL = {**_CMP, "!=": lambda a, b: a != b, ">=": lambda a, b: a >= b}


def _map(rng):
    variant = rng.randrange(5)
    k, c = rng.choice([v for v in range(-9, 10) if v]), rng.randint(-100, 100)
    lo = rng.randint(-3000, 0)
    hi = lo + rng.randint(100, 6000)
    params = (Param("int *", "out", "out"),) + _ARRAY
    loop = "    for (int i = 0; i < n; i++)"
    if variant == 0:
        body = (
            f"{loop} {{\n        int v = a[i] * {k} + {c};\n        if (v < {lo})\n            v = {lo};\n"
            f"        if (v > {hi})\n            v = {hi};\n        out[i] = v;\n    }}\n"
        )
        model = lambda out, a, n: (None, [[min(max(v * k + c, lo), hi) for v in a]])  # noqa: E731
    elif variant == 1:
        body = f"    int s = {c};\n{loop} {{\n        s += a[i];\n        out[i] = s;\n    }}\n"
        model = lambda out, a, n: (None, [[c + sum(a[: i + 1]) for i in range(n)]])  # noqa: E731
    elif variant == 2:
        body = f"{loop}\n        out[i] = a[n - 1 - i] * {k} + {c};\n"
        model = lambda out, a, n: (None, [[v * k + c for v in reversed(a)]])  # noqa: E731
    elif variant == 3:
        body = f"{loop}\n        out[i] = i == 0 ? a[0] + {c} : a[i] - {k} * a[i - 1];\n"
        model = lambda out, a, n: (None, [[a[i] - k * a[i - 1] if i else a[0] + c for i in range(n)]])  # noqa: E731
    else:
        body = f"{loop}\n        out[i] = a[i] > a[n - 1 - i] ? a[i] : a[n - 1 - i] + {c};\n"

        def model(out, a, n):
            return None, [[a[i] if a[i] > a[n - 1 - i] else a[n - 1 - i] + c for i in range(n)]]

    def sample(r):
        a, n = _array_sample(r)
        return n, a, n  # the out buffer is given by its length

    return Func("void", params, body, model, sample)


def _search(rng):
    variant = rng.randrange(4)
    params = _ARRAY + (Param("int", "key"),)
    d = rng.randint(-20, 20)
    target = f"key + {d}" if d >= 0 else f"key - {-d}"
    if variant in (0, 1):
        cmp = rng.choice(["==", "<", ">", "<=", ">=", "!="])
        fn = _CMP_ALL[cmp]
        if variant == 0:
            body = f"    for (int i = 0; i < n; i++)\n        if (a[i] {cmp} {target})\n            return i;\n    return -1;\n"

            def model(a, n, key):
                return next((i for i, v in enumerate(a) if fn(v, key + d)), -1), []
        else:
            body = (
                f"    int last = -1;\n    for (int i = 0; i < n; i++)\n        if (a[i] {cmp} {target})\n"
                f"            last = i;\n    return last;\n"
            )

            def model(a, n, key):
                return max((i for i, v in enumerate(a) if fn(v, key + d)), default=-1), []
    elif variant == 2:
        cmp = rng.choice(["<", "<="])
        fn = _CMP_ALL[cmp]
        body = (
            "    int lo = 0, hi = n;\n    while (lo < hi) {\n        int mid = lo + (hi - lo) / 2;\n"
            f"        if (a[mid] {cmp} {target})\n            lo = mid + 1;\n        else\n            hi = mid;\n"
            "    }\n    return lo;\n"
        )

        def model(a, n, key):
            return sum(1 for v in a if fn(v, key + d)), []
    else:
        below, above = rng.randint(0, 20), rng.randint(0, 20)
        body = (
            f"    int count = 0;\n    for (int i = 0; i < n; i++)\n"
            f"        if (a[i] - key <= {above} && key - a[i] <= {below})\n            count++;\n    return count;\n"
        )

        def model(a, n, key):
            return sum(1 for v in a if -below <= v - key <= above), []

    def sample(r):
        a, n = _array_sample(r, -40, 40)
        if variant == 2:
            a.sort()
        return a, n, r.choice(a) - d if a and r.random() < 0.6 else r.randint(-50, 50)

    return Func("int", params, body, model, sample)


# --- bits: unsigned 32-bit mixing steps ---


def _bits(rng):
    lines, steps = [], []
    for _ in range(rng.randint(2, 4)):
        op, k, c = rng.randrange(7), rng.randint(1, 31), rng.getrandbits(32)
        if op == 0:
            lines.append(f"x ^= x >> {k};")
            steps.append(lambda x, k=k: x ^ (x >> k))
        elif op == 1:
            lines.append(f"x ^= x << {k};")
            steps.append(lambda x, k=k: x ^ (x << k))
        elif op == 2:
            lines.append(f"x = (x << {k}) | (x >> {32 - k});")
            steps.append(lambda x, k=k: (x << k) | (x >> (32 - k)))
        elif op == 3:
            lines.append(f"x *= {c | 1:#x}u;")
            steps.append(lambda x, c=c | 1: x * c)
        elif op == 4:
            lines.append(f"x += {c:#x}u;")
            steps.append(lambda x, c=c: x + c)
        elif op == 5:
            lines.append(f"x &= {c:#x}u;")
            steps.append(lambda x, c=c: x & c)
        else:
            lines.append("x = ~x;")
            steps.append(lambda x: ~x)
    popcount = rng.random() < 0.3
    if popcount:
        lines.append("unsigned c = 0;\n    while (x) {\n        c += x & 1;\n        x >>= 1;\n    }\n    x = c;")

    def model(x):
        for step in steps:
            x = step(x) & 0xFFFFFFFF
        return (bin(x).count("1") if popcount else x), []

    body = "".join(f"    {line}\n" for line in lines) + "    return x;\n"
    return Func(
        "unsigned",
        (Param("unsigned", "x"),),
        body,
        model,
        lambda r: (r.choice([0, 1, 0xFFFFFFFF, r.getrandbits(32), r.getrandbits(8)]),),
    )


# --- branch: comparisons, an if-chain and a switch ---


def _branch(rng):
    t1, t2 = rng.randint(-300, 300), rng.randint(-300, 300)
    a, b, c, d = rng.randint(-9, 9), rng.randint(-99, 99), rng.randint(-9, 9), rng.randint(-99, 99)
    m = rng.choice([3, 7, 15])
    cases = sorted(rng.sample(range(m + 1), rng.randint(2, 4)))
    arms = {
        v: rng.choice(
            [
                ("y", lambda x, y: y),
                ("x + y", lambda x, y: x + y),
                ("x - y", lambda x, y: x - y),
                (f"y * {c}", lambda x, y: y * c),
                ("x ^ y", lambda x, y: x ^ y),
            ]
        )
        for v in cases
    }
    switch = "".join(f"    case {v}:\n        return {arms[v][0]};\n" for v in cases)
    body = (
        f"    if (x < {t1})\n        return {a} * x + {b};\n    if (y > {t2})\n        return x - {c} * y;\n"
        f"    switch (x & {m}) {{\n{switch}    default:\n        return {d};\n    }}\n"
    )

    def model(x, y):
        if x < t1:
            return a * x + b, []
        if y > t2:
            return x - c * y, []
        arm = arms.get(x & m)
        return (arm[1](x, y) if arm else d), []

    return Func(
        "int",
        (Param("int", "x"), Param("int", "y")),
        body,
        model,
        lambda r: (r.randint(-500, 500), r.randint(-500, 500)),
    )


# --- string (held out): read or rewrite a NUL-terminated string ---

_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?-_()"


def _text_sample(rng):
    letters = _ALPHABET[: rng.choice([3, 26, 62, len(_ALPHABET)])]
    return ("".join(rng.choice(letters) for _ in range(rng.choice([0, 1, rng.randint(2, 40)]))),)


def _string(rng):
    variant = rng.randrange(4)
    sample = _text_sample
    loop = "    for (; *s; s++)"
    if variant == 0:
        h0, mul, xor = rng.getrandbits(32), rng.choice([31, 33, 131, 16777619, 1099511628211]), rng.random() < 0.5
        step = "h = (h ^ (unsigned char)*s) * {m}ul;" if xor else "h = h * {m}ul + (unsigned char)*s;"
        body = f"    unsigned long h = {h0}ul;\n{loop}\n        {step.format(m=mul)}\n    return h;\n"

        def model(s):
            h = h0
            for ch in s.encode():
                h = ((h ^ ch) * mul if xor else h * mul + ch) & (2**64 - 1)
            return h, []

        return Func("unsigned long", (Param("const char *", "s", "str"),), body, model, sample)
    if variant == 1:
        chars = "".join(sorted(rng.sample("aeiouxyz0123 .!", rng.randint(2, 5))))
        test = " || ".join(f"*s == '{ch}'" for ch in chars)
        body = f"    int count = 0;\n{loop}\n        if ({test})\n            count++;\n    return count;\n"
        return Func(
            "int",
            (Param("const char *", "s", "str"),),
            body,
            lambda s: (sum(1 for ch in s if ch in chars), []),
            sample,
        )
    if variant == 2:
        k, upper = rng.randint(1, 25), rng.randrange(3)  # upper case: lowered, kept, or rotated by k too
        upper_step = ("*s = *s - 'A' + 'a';", "continue;", f"*s = 'A' + (*s - 'A' + {k}) % 26;")[upper]
        body = (
            f"{loop}\n        if (*s >= 'a' && *s <= 'z')\n            *s = 'a' + (*s - 'a' + {k}) % 26;\n"
            f"        else if (*s >= 'A' && *s <= 'Z')\n            {upper_step}\n"
        )

        def shift(ch):
            if ch.islower():
                return chr(97 + (ord(ch) - 97 + k) % 26)
            if ch.isupper():
                return (ch.lower(), ch, chr(65 + (ord(ch) - 65 + k) % 26))[upper]
            return ch

        return Func("void", (Param("char *", "s", "mstr"),), body, lambda s: (None, ["".join(map(shift, s))]), sample)
    chars = "".join(sorted(rng.sample(_ALPHABET[:26] + " .!", rng.randint(1, 6))))
    same = rng.random() < 0.5  # a run of one repeated character from the set, or of any characters from it
    member = " || ".join(f"*s == '{ch}'" for ch in chars)
    grow = f"({member}) && *s == prev" if same else f"{member}"
    body = (
        "    int best = 0, run = 0;\n    char prev = 0;\n" + loop + " {\n"
        f"        run = {grow} ? run + 1 : ({member}) ? 1 : 0;\n"
        "        prev = *s;\n        if (run > best)\n            best = run;\n    }\n    return best;\n"
    )

    def runs(s):
        best = run = 0
        prev = ""
        for ch in s:
            run = run + 1 if ch in chars and (ch == prev or not same) else 1 if ch in chars else 0
            prev, best = ch, max(best, run)
        return best, []

    return Func("int", (Param("const char *", "s", "str"),), body, runs, sample)


# --- struct (held out): a struct whose field order and types set its layout ---

_FIELD_TYPES = {"char": (-100, 100), "short": (-1000, 1000), "int": (-100_000, 100_000), "long": (-100_000, 100_000)}
_FIELD_NAMES = ("id", "count", "weight", "flags", "score", "level", "size", "kind", "offset", "total")


def _struct(rng):
    fields = tuple((rng.choice(list(_FIELD_TYPES)), name) for name in rng.sample(_FIELD_NAMES, rng.randint(3, 5)))
    decls = "struct rec {\n" + "".join(f"    {t} {n};\n" for t, n in fields) + "};\n"
    names = [n for _, n in fields]
    variant = rng.randrange(3)
    f1, f2, f3 = rng.sample(names, 3)
    k1, k2 = rng.choice([v for v in range(-9, 10) if v]), rng.randint(-9, 9)

    def record(r):
        return {n: r.randint(*_FIELD_TYPES[t]) for t, n in fields}

    if variant == 0:
        body = f"    return (long)p->{f1} * p->{f2} + {k1}L * p->{f3} - {k2};\n"
        return Func(
            "long",
            (Param("const struct rec *", "p", "struct"),),
            body,
            lambda p: (p[f1] * p[f2] + k1 * p[f3] - k2, []),
            lambda r: (record(r),),
            decls,
            fields,
        )
    if variant == 1:
        t = rng.randint(-50, 50)
        body = (
            f"    long s = 0;\n    for (int i = 0; i < n; i++)\n        if (a[i].{f2} > {t})\n"
            f"            s += a[i].{f1};\n    return s;\n"
        )
        return Func(
            "long",
            (Param("const struct rec *", "a", "sarr"), Param("int", "n")),
            body,
            lambda a, n: (sum(x[f1] for x in a if x[f2] > t), []),
            lambda r: ((recs := [record(r) for _ in range(r.choice([0, 1, r.randint(2, 12)]))]), len(recs)),
            decls,
            fields,
        )
    wide = [n for t, n in fields if t in ("int", "long")]
    if not wide:
        return _struct(rng)
    dst = rng.choice(wide)
    src = rng.choice([n for n in names if n != dst])
    body = f"    p->{dst} = p->{dst} * {k1} + p->{src};\n    return p->{dst} > {k2 * 100};\n"

    def model(p):
        out = dict(p)
        out[dst] = p[dst] * k1 + p[src]
        return int(out[dst] > k2 * 100), [out]

    return Func("int", (Param("struct rec *", "p", "struct"),), body, model, lambda r: (record(r),), decls, fields)


# --- recursion (held out) ---


def _recursion(rng):
    variant = rng.randrange(3)
    if variant == 0:
        a, b = rng.choice([(1, 1), (2, 1), (1, 2), (1, -1), (2, -1), (-1, 2), (0, 3)])
        c0, c1, c = rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-9, 9)
        body = (
            f"    if (n <= 1)\n        return {c0} + n * {c1}L;\n"
            f"    return {a} * {NAME}(n - 1) + {b} * {NAME}(n - 2) + {c};\n"
        )

        def model(n):
            if n <= 1:
                return c0 + n * c1, []
            return _checked(a * model(n - 1)[0] + b * model(n - 2)[0] + c), []

        return Func("long", (Param("int", "n"),), body, model, lambda r: (r.randint(-2, 24),))
    if variant == 1:
        m = rng.randint(3, 1_000_000)
        body = (
            f"    if (e == 0)\n        return 1 % {m};\n    long h = {NAME}(b, e / 2);\n    h = h * h % {m};\n"
            f"    if (e & 1)\n        h = h * b % {m};\n    return h;\n"
        )
        return Func(
            "long",
            (Param("long", "b"), Param("long", "e")),
            body,
            lambda b, e: (pow(b, e, m), []),
            lambda r: (r.randrange(m), r.choice([0, 1, r.randint(2, 10**12)])),
        )
    d, m, c = rng.randint(2, 5), rng.randint(2, 11), rng.randint(-9, 9)
    body = f"    if (n <= 0)\n        return {c};\n    return n % {m} + {NAME}(n / {d});\n"

    def digits(n):
        return (c if n <= 0 else n % m + digits(n // d)[0]), []

    return Func("long", (Param("long", "n"),), body, digits, lambda r: (r.choice([0, r.randint(1, 10**15)]),))


BUILDERS = {
    "arith": _arith,
    "loop": _loop,
    "reduce": _reduce,
    "map": _map,
    "bits": _bits,
    "branch": _branch,
    "search": _search,
    "string": _string,
    "struct": _struct,
    "recursion": _recursion,
}


# --- harness: C that reads the cases from stdin, calls `target` on each and prints one line per case ---

_FORMAT = {"int": "%d", "long": "%ld", "unsigned": "%u", "unsigned long": "%lu", "char": "%d", "short": "%d"}
MAX_LENGTH = 4096  # the harness buffers: arrays, strings and records per case
_HARNESS_HEAD = f"""#include <stdio.h>
#include <stdlib.h>

static long next(void)
{{
    long v;
    if (scanf("%ld", &v) != 1)
        exit(2);
    return v;
}}

static int length(void)
{{
    long n = next();
    if (n < 0 || n >= {MAX_LENGTH})
        exit(3);
    return (int)n;
}}

int main(void)
{{
    long cases = next();
    while (cases-- > 0) {{
"""


def _harness_case(func):
    """C statements that read one case's arguments, call `target` and print its line."""
    read, call, prints = [], [], []
    for param in func.params:
        name = param.name
        if param.kind == "scalar":
            read.append(f"{param.ctype} {name} = ({param.ctype})next();")
            call.append(name)
        elif param.kind in ("arr", "out"):
            read.append(f"static int {name}[{MAX_LENGTH}];")
            read.append(f"int {name}_len = length();")
            fill = "0" if param.kind == "out" else "(int)next()"
            read.append(f"for (int i = 0; i < {name}_len; i++)\n            {name}[i] = {fill};")
            call.append(name)
            if param.kind == "out":
                prints.append(
                    f'printf(" [");\n        for (int i = 0; i < {name}_len; i++)\n'
                    f'            printf(i ? " %d" : "%d", {name}[i]);\n        printf("]");'
                )
        elif param.kind in ("str", "mstr"):
            read.append(f"static char {name}[{MAX_LENGTH}];")
            read.append(f"int {name}_len = length();")
            read.append(f"for (int i = 0; i < {name}_len; i++)\n            {name}[i] = (char)next();")
            read.append(f"{name}[{name}_len] = 0;")
            call.append(name)
            if param.kind == "mstr":
                prints.append(f'printf(" [%s]", {name});')
        elif param.kind == "struct":
            read.append(f"static struct rec {name};")
            read.extend(f"{name}.{field} = ({ctype})next();" for ctype, field in func.fields)
            call.append(f"&{name}")
            if not param.ctype.startswith("const"):
                prints.extend(f'printf(" {_FORMAT[ctype]}", {name}.{field});' for ctype, field in func.fields)
        else:  # sarr
            read.append(f"static struct rec {name}[{MAX_LENGTH}];")
            read.append(f"int {name}_len = length();")
            fields = " ".join(f"{name}[i].{field} = ({ctype})next();" for ctype, field in func.fields)
            read.append(f"for (int i = 0; i < {name}_len; i++) {{\n            {fields}\n        }}")
            call.append(name)
    invoke = f"{NAME}({', '.join(call)})"
    void = func.ret == "void"
    first = [f"{invoke};", 'printf("-");'] if void else [f'printf("{_FORMAT[func.ret]}", {invoke});']
    return "".join(f"        {line}\n" for line in read + first + prints + ['printf("\\n");'])


def _case_tokens(func, args):
    tokens = []
    for param, value in zip(func.params, args, strict=True):
        if param.kind == "scalar":
            tokens.append(value)
        elif param.kind == "arr":
            tokens += [len(value), *value]
        elif param.kind == "out":
            tokens.append(value)
        elif param.kind in ("str", "mstr"):
            tokens += [len(value), *value.encode()]
        elif param.kind == "struct":
            tokens += [value[field] for _, field in func.fields]
        else:  # sarr
            tokens += [len(value), *(record[field] for record in value for _, field in func.fields)]
    return " ".join(map(str, tokens))


def _expected_line(func, result):
    value, outputs = result
    parts = ["-" if value is None else str(value)]
    for out in outputs:
        if isinstance(out, list):
            parts.append("[" + " ".join(map(str, out)) + "]")
        elif isinstance(out, dict):
            parts.append(" ".join(str(out[field]) for _, field in func.fields))
        else:
            parts.append(f"[{out}]")
    return " ".join(parts)


def _signature(func):
    params = ", ".join(p.ctype + ("" if p.ctype.endswith("*") else " ") + p.name for p in func.params)
    return f"{func.ret} {NAME}({params})"


def _sample_cases(func, rng):
    cases, lines, tries = [], [], 0
    while len(cases) < TESTS_PER_ITEM:
        tries += 1
        if tries > 50 * TESTS_PER_ITEM:
            raise RuntimeError("no test arguments keep the model inside the C type ranges")
        args = func.sample(rng)
        try:
            result = func.model(*args)
        except OverflowError:
            continue
        value = result[0]
        if value is not None and func.ret == "int" and not INT_MIN <= value <= INT_MAX:
            continue
        cases.append(_case_tokens(func, args))
        lines.append(_expected_line(func, result))
    return cases, lines


def build_item(split, seed, family=None):
    """Return the task for (`split`, `seed`) in the checker's schema; `family` pins one, held out of train splits.

    `header`, `reference`, `harness` and `stdin` are what the checker builds and runs; `prompt` shows
    `source`, the header's types and the reference, never a case; `expected` is the Python model's output for the cases.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "train" and family in HELD_OUT_FAMILIES:
        raise ValueError(f"family {family!r} is held out of the train split")
    rng = random.Random(f"asm:{split}:{seed}")
    roster = SEEN_FAMILIES if split == "train" else FAMILIES
    family = family or roster[seed % len(roster)]
    if family not in BUILDERS:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    while True:
        func = BUILDERS[family](rng)
        try:
            cases, expected = _sample_cases(func, rng)
            break
        except RuntimeError:
            continue
    signature = _signature(func)
    reference = f"{signature}\n{{\n{func.body}}}\n"
    source = func.decls + reference
    stdin = f"{len(cases)}\n" + "".join(f"{case}\n" for case in cases)
    return {
        "id": f"asm-{split}-{seed}",
        "split": split,
        "seed": seed,
        "family": family,
        "held_out": family in HELD_OUT_FAMILIES,
        "function": NAME,
        "header": f"{func.decls}{signature};\n",
        "reference": reference,
        "harness": _HARNESS_HEAD + _harness_case(func) + "    }\n    return 0;\n}\n",
        "stdin": stdin,
        "expected": "".join(f"{line}\n" for line in expected),
        "source": source,
        "prompt": f"{INSTRUCTIONS}\n\n```c\n{source}```",
        "key": item_key(source),
        "stdin_key": hashlib.sha256(stdin.encode()).hexdigest()[:16],
    }


def item_key(c_source):
    """Digest of a C reference with whitespace collapsed: equal keys mean the same task."""
    return hashlib.sha256(re.sub(r"\s+", " ", c_source).strip().encode()).hexdigest()[:16]


def eval_set(set_seed, per_family, split="eval"):
    """Return `per_family` items of every family for eval or dev set `set_seed`, families interleaved.

    An item whose reference repeats an earlier one of the set, or for an eval set any item of DEV_SETS, is skipped,
    so a smaller set is a prefix of a larger.
    """
    if split == "train":
        raise ValueError("eval_set draws eval or dev items; train items come from train_items")
    seen = set() if split == "dev" else {item["key"] for s in DEV_SETS for item in eval_set(s, SET_PER_FAMILY, "dev")}
    items, index = [], set_seed * EVAL_SEED_STRIDE
    while len(items) < per_family * len(FAMILIES):
        item = build_item(split, index, FAMILIES[len(items) % len(FAMILIES)])
        index += 1
        if item["key"] not in seen:
            seen.add(item["key"])
            items.append(item)
    return items


def reserved_keys(per_family=SET_PER_FAMILY):
    """Return the reference and stdin keys of every dev and final set item: the keys a train draw must skip."""
    items = [item for s in DEV_SETS for item in eval_set(s, per_family, "dev")]
    items += [item for s in FINAL_SETS for item in eval_set(s, per_family)]
    return frozenset(key for item in items for key in (item["key"], item["stdin_key"]))


def template_key(c_source):
    """Digest of a C reference with integer constants masked and whitespace collapsed: one key per family template."""
    masked = re.sub(r"\b0x[0-9a-fA-F]+u?\b|\b\d+u?\b", "N", c_source)
    masked = re.sub(r"-N\b", "N", re.sub(r"\(-N\)", "N", masked))
    return hashlib.sha256(re.sub(r"\s+", " ", masked).strip().encode()).hexdigest()[:16]


def is_held_template(item):
    """Whether the template-holdout ablation keeps `item`'s template out of its train draw."""
    return int(template_key(item["source"]), 16) % HOLDOUT_TEMPLATE_MODULUS == 0


def train_items(seed, count, exclude_keys=frozenset(), hold_templates=False):
    """Return `count` distinct train items for training seed `seed`.

    An item is skipped when its reference or stdin key is excluded, its reference repeats an earlier item's, or, with
    `hold_templates`, its template is held out (`is_held_template`).
    """
    items, seen, index = [], set(exclude_keys), seed * EVAL_SEED_STRIDE
    while len(items) < count:
        item = build_item("train", index)
        index += 1
        if seen.isdisjoint((item["key"], item["stdin_key"])) and not (hold_templates and is_held_template(item)):
            seen.add(item["key"])
            items.append(item)
    return items


def template_holdout_set(set_seed, per_family, train, exclude_keys=frozenset()):
    """Return eval items of HOLDOUT_FAMILIES from set `set_seed`: `per_family` held-template and `per_family` trained.

    A trained item's template is one of `train`'s; a held one's is held out (`is_held_template`), so a draw with
    `hold_templates` never trained it. Items carry `held_template`; none shares a reference or stdin key with `train`,
    `exclude_keys` or an earlier item. Sets up to the last of FINAL_SETS are refused: their indices hold scored items.
    """
    if set_seed <= max(FINAL_SETS):
        raise ValueError(f"template-holdout sets start above the final sets {FINAL_SETS}, got {set_seed}")
    trained = {template_key(item["source"]) for item in train}
    seen = set(exclude_keys) | {key for item in train for key in (item["key"], item["stdin_key"])}
    left = {(family, held): per_family for family in HOLDOUT_FAMILIES for held in (True, False)}
    items, index = [], set_seed * EVAL_SEED_STRIDE
    while any(left.values()):
        family = HOLDOUT_FAMILIES[index % len(HOLDOUT_FAMILIES)]
        item = build_item("eval", index, family)
        index += 1
        held = is_held_template(item)
        if not left[family, held] or not seen.isdisjoint((item["key"], item["stdin_key"])):
            continue
        if not held and template_key(item["source"]) not in trained:
            continue
        seen.update((item["key"], item["stdin_key"]))
        left[family, held] -= 1
        items.append({**item, "held_template": held})
    return items


def family_set(set_seed, per_family, families, exclude_keys=frozenset()):
    """Return `per_family` eval items of each of `families` from set `set_seed`, families interleaved.

    No item shares a reference or stdin key with `exclude_keys` or an earlier item. Sets below FIRST_POST_HOC_SET are
    refused: their indices hold dev, final or template-holdout items.
    """
    if set_seed < FIRST_POST_HOC_SET:
        raise ValueError(f"post-hoc sets start at {FIRST_POST_HOC_SET}, got {set_seed}")
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise ValueError(f"families must be among {FAMILIES}, got {sorted(unknown)}")
    seen, items, index = set(exclude_keys), [], set_seed * EVAL_SEED_STRIDE
    while len(items) < per_family * len(families):
        item = build_item("eval", index, families[len(items) % len(families)])
        index += 1
        if seen.isdisjoint((item["key"], item["stdin_key"])):
            seen.update((item["key"], item["stdin_key"]))
            items.append(item)
    return items
