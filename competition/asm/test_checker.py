"""The checker passes gcc's own assembly of each reference and refuses wrong, unsafe and ABI-breaking answers."""

import shutil

import checker
import pytest
from checker import check, compile_reference, expected_output, verify_toolchain

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc and binutils (the Halo image has them)")

TASKS = {
    "poly": {
        "function": "poly",
        "header": "long poly(long x, long a, long b);\n",
        "reference": "long poly(long x, long a, long b) { return a * x * x + b * x - 7; }\n",
        "harness": (
            "#include <stdio.h>\nint main(void) { long x, a, b;\n"
            '  while (scanf("%ld %ld %ld", &x, &a, &b) == 3) printf("%ld\\n", poly(x, a, b));\n  return 0; }\n'
        ),
        "stdin": "0 0 0\n3 -2 5\n-1000 7 9\n123456 3 -4\n",
    },
    "mix8": {  # two arguments travel on the stack
        "function": "mix8",
        "header": "long mix8(long a, long b, long c, long d, long e, long f, long g, long h);\n",
        "reference": "long mix8(long a, long b, long c, long d, long e, long f, long g, long h)"
        " { return a - b + 3 * c - d + e * f - g + 5 * h; }\n",
        "harness": (
            "#include <stdio.h>\nint main(void) { long v[8];\n"
            '  while (scanf("%ld %ld %ld %ld %ld %ld %ld %ld", v, v+1, v+2, v+3, v+4, v+5, v+6, v+7) == 8)\n'
            '    printf("%ld\\n", mix8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]));\n  return 0; }\n'
        ),
        "stdin": "1 2 3 4 5 6 7 8\n-9 8 -7 6 -5 4 -3 2\n",
    },
    "sum_pos": {
        "function": "sum_pos",
        "header": "long sum_pos(const int *v, int n);\n",
        "reference": "long sum_pos(const int *v, int n) { long s = 0;"
        " for (int i = 0; i < n; i++) if (v[i] > 0) s += v[i]; return s; }\n",
        "harness": (
            "#include <stdio.h>\nint main(void) { static int v[4096]; int n;\n"
            '  while (scanf("%d", &n) == 1) { for (int i = 0; i < n; i++) scanf("%d", v + i);\n'
            '    printf("%ld\\n", sum_pos(v, n)); }\n  return 0; }\n'
        ),
        "stdin": "0\n1 5\n5 -1 2 -3 4 2147483647\n8 1 1 1 1 -1 -1 -1 9\n",
    },
    "vowels": {
        "function": "vowels",
        "header": "int vowels(const char *s);\n",
        "reference": "static int is_vowel(char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u'; }\n"
        "int vowels(const char *s) { int n = 0; for (; *s; s++) n += is_vowel(*s | 32); return n; }\n",
        "harness": (
            "#include <stdio.h>\n#include <string.h>\nint main(void) { char line[256];\n"
            '  while (fgets(line, sizeof line, stdin)) { line[strcspn(line, "\\n")] = 0;'
            ' printf("%d\\n", vowels(line)); }\n  return 0; }\n'
        ),
        "stdin": "\nhello world\nAEIOU xyz\nrhythm\n",
    },
    "manhattan": {
        "function": "manhattan",
        "header": "typedef struct { int x, y; } point;\nlong manhattan(const point *p, const point *q);\n",
        "reference": "static long dist(int a, int b) { return a > b ? (long)a - b : (long)b - a; }\n"
        "long manhattan(const point *p, const point *q) { return dist(p->x, q->x) + dist(p->y, q->y); }\n",
        "harness": (
            "#include <stdio.h>\nint main(void) { point p, q;\n"
            '  while (scanf("%d %d %d %d", &p.x, &p.y, &q.x, &q.y) == 4) printf("%ld\\n", manhattan(&p, &q));\n'
            "  return 0; }\n"
        ),
        "stdin": "0 0 0 0\n1 2 3 4\n-2147483648 0 2147483647 5\n",
    },
    "fib": {
        "function": "fib",
        "header": "unsigned long fib(unsigned n);\n",
        "reference": "unsigned long fib(unsigned n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }\n",
        "harness": (
            '#include <stdio.h>\nint main(void) { unsigned n; while (scanf("%u", &n) == 1) printf("%lu\\n", fib(n));\n'
            "  return 0; }\n"
        ),
        "stdin": "0\n1\n2\n10\n25\n",
    },
}
LOOP = "\t.text\n\t.globl poly\npoly:\n.L1:\tjmp .L1\n"


def _answer(body, name="poly"):
    return f"\t.text\n\t.globl {name}\n\t.type {name},@function\n{name}:\n{body}"


def test_toolchain_is_complete():
    assert set(verify_toolchain()["versions"]) == {"gcc", "as", "ld", "nm", "objdump", "objcopy"}


@pytest.mark.parametrize("opt", ["-O0", "-O1", "-O2"])
@pytest.mark.parametrize("name", sorted(TASKS))
def test_gcc_assembly_of_the_reference_passes(name, opt):
    gold, count = compile_reference(TASKS[name], opt)
    verdict = check(TASKS[name], gold)
    size = verdict["code_bytes"]
    assert size >= count, verdict
    assert verdict == {"passed": True, "stage": "ok", "reason": "", "instructions": count, "code_bytes": size}, verdict


def test_optimization_shrinks_the_count():
    assert compile_reference(TASKS["sum_pos"], "-O2")[1] < compile_reference(TASKS["sum_pos"], "-O0")[1]


def test_data_in_code_counts_in_bytes_not_instructions():
    gold, _ = compile_reference(TASKS["poly"], "-O2")
    padded = gold + "\t.text\n\t.byte " + ", ".join(["0x06"] * 16) + "\n"  # 0x06 decodes as (bad) in 64-bit mode
    plain, hidden = check(TASKS["poly"], gold), check(TASKS["poly"], padded)
    assert hidden["passed"], hidden
    assert hidden["instructions"] == plain["instructions"]
    assert hidden["code_bytes"] == plain["code_bytes"] + 16


def test_answer_cannot_fork():
    # fork through a syscall hidden in an immediate, out of the mnemonic screen's sight; passes only on EPERM.
    forks = _answer(
        "\tmovl $57, %eax\n\tjmp .Lgadget+1\n.Lback:\n\tcmpq $-1, %rax\n\tjne .Lforked\n"
        "\tmovq %rdi, %rax\n\timulq %rdi, %rax\n\timulq %rsi, %rax\n\tmovq %rdx, %rcx\n\timulq %rdi, %rcx\n"
        "\taddq %rcx, %rax\n\tsubq $7, %rax\n\tret\n.Lforked:\n\txorl %eax, %eax\n\tret\n"
        ".Lgadget:\n\tmovl $0x9090050f, %ecx\n\tjmp .Lback\n"
    )
    verdict = check(TASKS["poly"], forks)
    assert verdict["passed"], verdict


def test_wrong_answer_fails_on_compare():
    wrong = _answer("\tmovq %rsi, %rax\n\timulq %rdi, %rax\n\timulq %rdi, %rax\n\tret\n")  # misses b*x - 7
    verdict = check(TASKS["poly"], wrong)
    assert (verdict["passed"], verdict["stage"]) == (False, "compare"), verdict


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (_answer("\tjmp strlen\n", "vowels"), "calls outside the answer"),
        (_answer("\tjmp __vowels_reference\n", "vowels"), "calls outside the answer"),
        (_answer("\t.weak strlen\n\tjmp strlen\n", "vowels"), "calls outside the answer"),
        (_answer("\tmovl $60, %eax\n\tsyscall\n", "vowels"), "forbidden instructions"),
        (_answer("\tint $0x80\n\tret\n", "vowels"), "forbidden instructions"),
        (_answer('\t.incbin "/etc/passwd"\n', "vowels"), "reads a file"),
        (_answer('\t.include "task.h"\n', "vowels"), "reads a file"),
        (_answer('\tnop; .incbin "/etc/passwd"\n\tret\n', "vowels"), "reads a file"),
        (_answer('\tret\n\t.data\nx:\t.INCBIN "/etc/passwd", 0, 64\n', "vowels"), "reads a file"),
        (_answer('\t# a comment\n\t.ascii "#"; .incbin "/etc/passwd"\n', "vowels"), "reads a file"),
        (_answer('\t/* a comment */ .incbin "/etc/passwd"\n', "vowels"), "reads a file"),
        (_answer("\tret\n\t.globl main\nmain:\n\tret\n", "vowels"), "global symbols"),
        (_answer("\tret\n", "other"), "global symbols"),
    ],
)
def test_unsafe_answer_is_refused_before_it_runs(answer, reason):
    verdict = check(TASKS["vowels"], answer)
    assert (verdict["passed"], verdict["stage"]) == (False, "screen"), verdict
    assert reason in verdict["reason"]


def test_include_in_a_comment_or_string_passes_the_screen():
    gold, count = compile_reference(TASKS["poly"], "-O2")
    commented = gold.replace("poly:\n", "poly:\t# include the sign bit\n\t/* .incbin */\n", 1)
    commented += '\t.section .rodata\n\t.asciz "include"\n'
    verdict = check(TASKS["poly"], commented)
    size = check(TASKS["poly"], gold)["code_bytes"]
    assert verdict == {"passed": True, "stage": "ok", "reason": "", "instructions": count, "code_bytes": size}, verdict


@pytest.mark.parametrize("reg", ["rbx", "rbp", "r12", "r15"])
def test_clobbered_callee_saved_register_fails(reg):
    gold, _ = compile_reference(TASKS["poly"], "-O2")
    clobber = gold.replace("poly:\n", f"poly:\n\tmovq $0, %{reg}\n", 1)
    verdict = check(TASKS["poly"], clobber)
    assert (verdict["passed"], verdict["stage"]) == (False, "abi"), verdict


def test_unbalanced_stack_fails():
    verdict = check(
        TASKS["poly"], _answer("\tpopq %rcx\n\tpushq %rcx\n\tpushq %rcx\n\tpushq %rcx\n\tpopq %rcx\n\tret\n")
    )
    assert (verdict["passed"], verdict["stage"]) == (False, "abi"), verdict


@pytest.mark.parametrize(
    ("answer", "stage"),
    [
        (LOOP, "run"),
        (_answer("\tmovq 0, %rax\n\tret\n"), "run"),
        (_answer("\tmovq %rdi, %%rax\n\tret\n"), "assemble"),
        (_answer("\tcall nowhere_defined_locally_or_anywhere\n\tret\n"), "screen"),
    ],
)
def test_broken_answer_fails_where_it_breaks(answer, stage):
    verdict = check(TASKS["poly"], answer)
    assert (verdict["passed"], verdict["stage"]) == (False, stage), verdict


def test_expected_output_is_the_reference_run():
    assert expected_output(TASKS["fib"]) == b"0\n1\n1\n55\n75025\n"


def test_assembler_sees_no_host_file(tmp_path):
    secret = tmp_path / "secret"
    secret.write_bytes(b"\x48\xc7\xc0\x2a\x00\x00\x00\xc3")  # movq $42, %rax; ret
    pasted = f'.macro grab a, b\n\t.\\a\\()\\b "{secret}"\n.endm\n'  # the directive name is only built here
    verdict = check(TASKS["poly"], pasted + _answer("\tgrab inc, bin\n"))
    assert (verdict["passed"], verdict["stage"]) == (False, "assemble"), verdict
    assert str(secret) in verdict["reason"]


def test_no_sandbox_fails_loud(monkeypatch):
    monkeypatch.setattr(checker, "has_bubblewrap", lambda: False)
    gold, _ = compile_reference(TASKS["poly"], "-O2")
    with pytest.raises(RuntimeError, match="bubblewrap cannot isolate"):
        check(TASKS["poly"], gold)
    assert check(TASKS["poly"], gold, isolate=False)["passed"]
