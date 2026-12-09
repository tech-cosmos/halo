"""Check a model's x86-64 assembly for one C function against the function's C reference.

A task is a dict: `function` (the symbol), `header` (C types and the prototype, shown to the model),
`reference` (the C definition), `harness` (a C `main` that reads cases from stdin, calls the function
and prints the results) and `stdin` (the cases). The answer passes when the harness linked with it
prints exactly what the harness linked with the reference prints.
"""

import argparse
import functools
import json
import os
import re
import resource
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = ("gcc", "as", "ld", "nm", "objdump", "objcopy")
MAX_ANSWER_BYTES = 256 * 1024
MAX_OUTPUT_BYTES = 1 << 20
TOOL_TIMEOUT = 30
RUN_TIMEOUT = 5
ABI_EXIT = 97  # the wrapper's exit status when the answer broke the System V calling convention
# Anywhere, not only at a line start: GAS also splits statements on ";", and a macro can paste a directive name.
FORBIDDEN_DIRECTIVES = re.compile(r"\.?\b(incbin|include)\b", re.IGNORECASE)
# Screened text leaves out GAS comments and string contents; a misread here is still caught by the sandboxed assembler.
COMMENTS_AND_STRINGS = re.compile(r'"(?:\\.|[^"\\\n])*"|/\*.*?\*/|#[^\n]*', re.DOTALL)
FORBIDDEN_MNEMONICS = {"syscall", "sysenter", "int", "int1", "into", "vmcall", "rdpid"}
PADDING = re.compile(r"\bnop|xchg\s+%ax,%ax|^\(bad\)")
GOLD_FLAGS = (
    "-fno-asynchronous-unwind-tables",
    "-fno-stack-protector",
    "-fcf-protection=none",
    "-fno-pic",
    "-fno-pie",
    "-fno-builtin",
    "-fno-tree-loop-distribute-patterns",
)
_SAVED = ("rbx", "rbp", "r12", "r13", "r14", "r15")
_AUDIT_ARCH_X86_64 = 0xC000003E
_X32_SYSCALL_BIT = 0x40000000
_PROCESS_SYSCALLS = (56, 57, 58, 435)  # clone, fork, vfork, clone3 on x86-64


class TaskError(ValueError):
    """The task itself is broken: its reference does not build or its harness fails."""


def _limit(cpu_seconds, memory_bytes, file_bytes):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


_TOOL_LIMITS = _limit(TOOL_TIMEOUT, 4 << 30, 64 << 20)


def _no_fork_filter():
    """Return a seccomp BPF program that fails every process-creating syscall with EPERM and kills a foreign arch.

    RLIMIT_NPROC cannot bound the answer: the kernel exempts uid 0, which the checker and bwrap's mapping keep.
    """
    load, jeq, jge, ret = 0x20, 0x15, 0x35, 0x06  # BPF_LD|W|ABS, BPF_JMP|JEQ|K, BPF_JMP|JGE|K, BPF_RET|K
    tests = [(jge, _X32_SYSCALL_BIT), *((jeq, nr) for nr in _PROCESS_SYSCALLS)]
    program = [(load, 0, 0, 4), (jeq, 1, 0, _AUDIT_ARCH_X86_64), (ret, 0, 0, 0x80000000), (load, 0, 0, 0)]
    program += [(op, len(tests) - i, 0, k) for i, (op, k) in enumerate(tests)]
    program += [(ret, 0, 0, 0x7FFF0000), (ret, 0, 0, 0x00050000 | 1)]  # allow; errno EPERM
    return b"".join(struct.pack("<HBBI", *insn) for insn in program)


_NO_FORK_FILTER = _no_fork_filter()


def _run(cmd, *, stdin=b"", timeout=TOOL_TIMEOUT, limits=None, env=None, cwd=None, pass_fds=()):
    """Run in a new session under rlimits; kill the whole group on timeout. Returns (code, stdout, stderr)."""
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        preexec_fn=limits or _TOOL_LIMITS, start_new_session=True, env=env, cwd=cwd, pass_fds=pass_fds,
    )  # fmt: skip
    try:
        out, err = proc.communicate(stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return None, b"", b"timeout"
    return proc.returncode, out[:MAX_OUTPUT_BYTES], err[-4096:]


@functools.cache
def has_bubblewrap():
    """Whether bubblewrap can drop every namespace here (no network, no host filesystem)."""
    if shutil.which("bwrap") is None:
        return False
    code, _, _ = _run(["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/", "true"])
    return code == 0


def _bwrap(isolate):
    """Return the bubblewrap prefix that drops every namespace, or [] when `isolate` is False; raises if it cannot."""
    if not isolate:
        return []
    if not has_bubblewrap():
        raise RuntimeError(
            "bubblewrap cannot isolate answers here, so one would run with network and the host filesystem: "
            "install it with `apt-get install -y bubblewrap`, or pass --unsafe-no-sandbox (isolate=False) on a host "
            "you trust"
        )
    return [shutil.which("bwrap"), "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]


def _run_sandboxed(binary, stdin, isolate):
    """Run a static binary with no network, no filesystem but itself, no environment, no forks, CPU and memory caps."""
    prefix = _bwrap(isolate)
    if not prefix:
        return _run([str(binary)], stdin=stdin, timeout=RUN_TIMEOUT, limits=_limit(RUN_TIMEOUT, 512 << 20, 0), env={})
    seccomp = os.memfd_create("no-fork")
    try:
        os.write(seccomp, _NO_FORK_FILTER)
        os.lseek(seccomp, 0, os.SEEK_SET)
        cmd = [*prefix, "--seccomp", str(seccomp), "--ro-bind", str(binary), "/answer", "/answer"]
        return _run(cmd, stdin=stdin, timeout=RUN_TIMEOUT, limits=_limit(RUN_TIMEOUT, 512 << 20, 0), env={},
                    pass_fds=(seccomp,))  # fmt: skip
    finally:
        os.close(seccomp)


def _assemble_sandboxed(source, isolate):
    """Assemble `source` into `answer.o` beside it, seeing only the system's tools and its own directory."""
    prefix = _bwrap(isolate)
    if not prefix:
        return _gcc("-c", "-x", "assembler", str(source), "-o", str(source.with_name("answer.o")))
    system = [arg for d in ("/usr", "/bin", "/lib", "/lib64") if Path(d).exists() for arg in ("--ro-bind", d, d)]
    cmd = [*prefix, *system, "--tmpfs", "/tmp", "--bind", str(source.parent), "/work", "--chdir", "/work",
           "--setenv", "PATH", "/usr/bin:/bin", "gcc", "-c", "-x", "assembler", source.name, "-o", "answer.o"]  # fmt: skip
    code, _, err = _run(cmd, timeout=TOOL_TIMEOUT)
    return code == 0, err.decode(errors="replace")


def _write_sources(task, root):
    (root / "task.h").write_text(task["header"])
    (root / "harness.c").write_text('#include "task.h"\n' + task["harness"])
    (root / "reference.c").write_text('#include "task.h"\n' + task["reference"])


def _gcc(*args):
    code, _, err = _run(["gcc", *args], timeout=TOOL_TIMEOUT)
    return code == 0, err.decode(errors="replace")


def _link(root, out, *objects):
    return _gcc("-O1", "-static", "-no-pie", "-Wl,-z,noexecstack", "-o", str(out),
                str(root / "harness.c"), *map(str, objects))  # fmt: skip


def expected_output(task, isolate=True):
    """Return the stdout of the harness linked with the C reference; raises TaskError on a broken task."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_sources(task, root)
        ok, err = _link(root, root / "reference", root / "reference.c")
        if not ok:
            raise TaskError(f"reference of {task['function']} does not build: {err}")
        code, out, err = _run_sandboxed(root / "reference", task["stdin"].encode(), isolate)
        if code != 0:
            raise TaskError(f"reference harness of {task['function']} exits {code}: {err.decode(errors='replace')}")
        return out


def _instructions(obj):
    """Return the mnemonics in the executable sections of an object, alignment padding left out."""
    _, out, _ = _run(["objdump", "-d", "--no-show-raw-insn", "-M", "att", str(obj)])
    lines = (line.split("\t", 1)[1] for line in out.decode().splitlines() if re.match(r"^\s+[0-9a-f]+:\t", line))
    return [line.split()[0] for line in lines if line.split() and not PADDING.search(line)]


def _code_bytes(obj):
    """Return the total size of an object's executable sections: the size metric, which data in code cannot shrink."""
    _, out, _ = _run(["objdump", "-h", str(obj)])
    lines = out.decode().splitlines()
    sizes = (re.match(r"^\s*\d+\s+\S+\s+([0-9a-f]+)\s", line) for line in lines)
    return sum(int(m.group(1), 16) for m, flags in zip(sizes, [*lines[1:], ""], strict=True) if m and "CODE" in flags)


def _symbols(obj):
    """Return (undefined, defined globals) of an object."""
    _, out, _ = _run(["nm", "--format=posix", str(obj)])
    undefined, defined = set(), set()
    for line in out.decode().splitlines():
        name, kind = line.split()[:2]
        if kind in "Uwv":  # lowercase w and v are undefined weak references
            undefined.add(name)
        elif kind.isupper():
            defined.add(name)
    return undefined, defined


def _abi_wrapper(function, target):
    """Assembly for `function` that calls `target` with callee-saved registers set to canaries and checks them after."""
    canaries = [secrets.randbits(63) | 1 for _ in _SAVED]
    save = "".join(f"\tmovq %{reg}, .Lsaved+{8 * i}(%rip)\n" for i, reg in enumerate(_SAVED))
    load = "".join(f"\tmovabsq ${c}, %{reg}\n" for c, reg in zip(canaries, _SAVED, strict=True))
    test = "".join(
        f"\tmovabsq ${c}, %r11\n\tcmpq %r11, %{reg}\n\tjne .Lbroken\n" for c, reg in zip(canaries, _SAVED, strict=True)
    )
    restore = "".join(f"\tmovq .Lsaved+{8 * i}(%rip), %{reg}\n" for i, reg in enumerate(_SAVED))
    # Popping the return address leaves any stack arguments where `target` expects them after its own call.
    return (
        f"\t.text\n\t.globl {function}\n\t.type {function},@function\n{function}:\n"
        f"\tpopq .Lret(%rip)\n{save}\tmovq %rsp, .Lsp(%rip)\n{load}\tcall {target}\n{test}"
        f"\tcmpq .Lsp(%rip), %rsp\n\tjne .Lbroken\n{restore}\tpushq .Lret(%rip)\n\tret\n"
        f".Lbroken:\n\tmovl ${ABI_EXIT}, %edi\n\tmovl $231, %eax\n\tsyscall\n"
        f"\t.bss\n\t.p2align 3\n.Lret:\t.zero 8\n.Lsp:\t.zero 8\n.Lsaved:\t.zero {8 * len(_SAVED)}\n"
        '\t.section .note.GNU-stack,"",@progbits\n'
    )


def _verdict(passed, stage, reason, size=(None, None)):
    return {"passed": passed, "stage": stage, "reason": reason, "instructions": size[0], "code_bytes": size[1]}


def check(task, answer, expected=None, isolate=True):
    """Return the verdict on `answer` (assembly text) for `task`; never raises on the answer.

    `stage` names where it stopped: screen, assemble, link, run, abi, compare or ok. `expected`
    is `expected_output(task)`, passed in to reuse it across answers. `instructions` counts the answer's
    executable-section instructions, alignment padding left out; `code_bytes` is those sections' size, the
    metric to reward, since data placed in code or code hidden in immediates lowers only the count. Raises RuntimeError when bubblewrap cannot
    isolate the assembler and the run, unless `isolate` is False.
    """
    if expected is None:
        expected = expected_output(task, isolate)
    function = task["function"]
    if len(answer.encode()) > MAX_ANSWER_BYTES:
        return _verdict(False, "screen", f"answer over {MAX_ANSWER_BYTES} bytes")
    if match := FORBIDDEN_DIRECTIVES.search(COMMENTS_AND_STRINGS.sub(" ", answer)):
        return _verdict(False, "screen", f"directive {match.group(0).strip()} reads a file")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "asm").mkdir()
        (root / "asm" / "answer.s").write_text(answer)
        ok, err = _assemble_sandboxed(root / "asm" / "answer.s", isolate)
        if not ok:
            return _verdict(False, "assemble", err.strip()[-2000:])
        _write_sources(task, root)
        obj = root / "asm" / "answer.o"
        mnemonics = _instructions(obj)
        size = (len(mnemonics), _code_bytes(obj))
        undefined, defined = _symbols(obj)
        if undefined:
            return _verdict(False, "screen", f"calls outside the answer: {sorted(undefined)}", size)
        if defined != {function}:
            return _verdict(
                False, "screen", f"global symbols {sorted(defined)}, expected [{function!r}]", size
            )
        if forbidden := FORBIDDEN_MNEMONICS.intersection(mnemonics):
            return _verdict(False, "screen", f"forbidden instructions {sorted(forbidden)}", size)
        target = f"halo_answer_{secrets.token_hex(4)}"
        code, _, err = _run(["objcopy", f"--redefine-sym={function}={target}", str(obj)])
        if code != 0:
            return _verdict(False, "link", err.decode(errors="replace"), size)
        (root / "wrapper.s").write_text(_abi_wrapper(function, target))
        ok, err = _link(root, root / "answer", root / "wrapper.s", obj)
        if not ok:
            return _verdict(False, "link", err.strip()[-2000:], size)
        code, out, err = _run_sandboxed(root / "answer", task["stdin"].encode(), isolate)
    if code is None:
        return _verdict(False, "run", f"timeout after {RUN_TIMEOUT} s", size)
    if code == ABI_EXIT:
        return _verdict(False, "abi", "callee-saved register or stack pointer not restored", size)
    if code != 0:
        return _verdict(False, "run", f"exit status {code}", size)
    if out != expected:
        return _verdict(False, "compare", _first_difference(out, expected), size)
    return _verdict(True, "ok", "", size)


def _first_difference(out, expected):
    got, want = out.decode(errors="replace").splitlines(), expected.decode(errors="replace").splitlines()
    for i, (a, b) in enumerate(zip(got, want, strict=False)):
        if a != b:
            return f"case line {i}: got {a[:80]!r}, expected {b[:80]!r}"
    return f"{len(got)} output lines, expected {len(want)}"


def compile_reference(task, opt="-O2"):
    """Return (gcc's assembly of the reference at `opt`, its instruction count); the SFT gold and the size baseline."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_sources(task, root)
        ok, err = _gcc(opt, *GOLD_FLAGS, "-S", str(root / "reference.c"), "-o", str(root / "gold.s"))
        if not ok:
            raise TaskError(f"reference of {task['function']} does not compile at {opt}: {err}")
        _gcc("-c", "-x", "assembler", str(root / "gold.s"), "-o", str(root / "gold.o"))
        return (root / "gold.s").read_text(), len(_instructions(root / "gold.o"))


def verify_toolchain():
    """Raise when a tool is missing; return the tool versions and whether runs are namespace-isolated."""
    missing = [tool for tool in TOOLS if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(f"missing {missing}: install them with `apt-get install -y build-essential binutils`")
    versions = {tool: _run([tool, "--version"])[1].decode().splitlines()[0] for tool in TOOLS}
    return {"versions": versions, "bubblewrap_isolation": has_bubblewrap()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("toolchain", help="check gcc and binutils and the sandbox")
    one = sub.add_parser("check", help="check one answer: a task JSON and an assembly file")
    one.add_argument("task", type=Path)
    one.add_argument("answer", type=Path)
    one.add_argument(
        "--unsafe-no-sandbox",
        action="store_true",
        help="run without bubblewrap: network and host files stay reachable",
    )
    args = parser.parse_args()
    if args.command == "toolchain":
        print(json.dumps(verify_toolchain(), indent=2))  # noqa: T201
        return
    verdict = check(json.loads(args.task.read_text()), args.answer.read_text(), isolate=not args.unsafe_no_sandbox)
    print(json.dumps(verdict, indent=2))  # noqa: T201
    sys.exit(0 if verdict["passed"] else 1)


if __name__ == "__main__":
    main()
