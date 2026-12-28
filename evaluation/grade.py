# SPDX-License-Identifier: Apache-2.0
"""Grade an extracted JSONL in a disposable, offline Linux x86-64 VM as an unprivileged user."""

import argparse
import concurrent.futures as futures
import ctypes as C
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import struct
import tempfile

DATASET = "42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f"
GRADER = "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pass_rates(scores):
    count = len(scores)
    base = sum(r["base"][0] == "pass" for r in scores)
    plus = sum(r["base"][0] == r["plus"][0] == "pass" for r in scores)
    return dict(
        tasks=count,
        base_passed=base,
        plus_passed=plus,
        base_pass_at_1=base / count,
        plus_pass_at_1=plus / count,
    )


def isolate(work, tmp, *, scoring):
    """Linux x86_64. Fail closed even on hosts without unprivileged user namespaces."""
    import resource

    require(os.geteuid() != 0, "refusing root execution")
    lib = C.CDLL(None, use_errno=True)
    sec = C.CDLL("libseccomp.so.2")
    require(lib.prctl(38, 1, 0, 0, 0) == 0, "no_new_privs unavailable")
    # Landlock ABI 3 includes TRUNCATE. Restrict access to the paths below.
    abi = lib.syscall(444, 0, 0, 1)
    require(abi >= 3, f"need Landlock ABI 3 or newer, found {abi}")
    rights = (1 << 15) - 1
    mask = C.c_uint64(rights)
    fd = lib.syscall(444, C.byref(mask), 8, 0)
    require(fd >= 0, "landlock_create_ruleset failed")

    def allow(path, access):
        if not Path(path).exists():
            return
        parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
        rule = C.create_string_buffer(struct.pack("=Qi", access, parent))
        require(
            lib.syscall(445, fd, 1, rule, 0) == 0, f"Landlock rule failed for {path}"
        )
        os.close(parent)

    for path in ("/usr", "/lib", "/lib64", "/bin", "/sbin"):
        allow(path, 13)  # read, list, execute
    for path in (
        "/etc/gitconfig",
        "/etc/ld.so.cache",
        "/etc/localtime",
        "/etc/passwd",
        "/etc/group",
        "/dev/urandom",
        "/dev/random",
    ):
        allow(path, 4)
    allow("/dev/null", 6 | (1 << 14))
    for path in {work, tmp}:
        allow(path, rights)
    require(lib.syscall(446, fd, 0) == 0, "landlock_restrict_self failed")
    os.close(fd)
    sec.seccomp_init.restype = C.c_void_p
    ctx = C.c_void_p(sec.seccomp_init(0x7FFF0000))
    require(ctx.value, "seccomp_init failed")
    deny = (
        "socket connect bind listen accept accept4 ptrace process_vm_readv process_vm_writev "
        "kill tkill tgkill pidfd_send_signal pidfd_getfd io_uring_setup setsid setpgid unshare setns mount "
        "bpf keyctl add_key request_key perf_event_open"
    ).split()
    if scoring:
        deny += "execve execveat clone clone3 fork vfork".split()
    for name in deny:
        num = sec.seccomp_syscall_resolve_name(name.encode())
        require(
            num >= 0 and sec.seccomp_rule_add(ctx, 0x50001, num, 0) == 0,
            f"seccomp rule {name}",
        )
    require(sec.seccomp_load(ctx) == 0, "seccomp_load failed")
    sec.seccomp_release(ctx)
    resource.setrlimit(resource.RLIMIT_NPROC, (1024, 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))


def score_problem(job):
    # EvalPlus forks one process per suite. Restrict it in the freshly created
    # temporary directory, before reliability_guard and before any generated code.
    import evalplus.eval as ep
    from evalplus.evaluate import check_correctness

    original = ep.reliability_guard

    def guard(**kwargs):
        isolate(os.getcwd(), tempfile.gettempdir(), scoring=True)
        original(**kwargs)

    with tempfile.TemporaryDirectory() as private:
        old = tempfile.tempdir
        tempfile.tempdir = private
        ep.reliability_guard = guard
        try:
            return check_correctness("humaneval", 0, *job, fast_check=False)
        finally:
            tempfile.tempdir = old
            ep.reliability_guard = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("solutions", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, default=Path("grades.jsonl"))
    args = parser.parse_args()
    require(
        platform.system() == "Linux"
        and platform.machine() == "x86_64"
        and os.geteuid() != 0,
        "Use unprivileged Linux x86-64",
    )
    require(
        hashlib.sha256(args.dataset.read_bytes()).hexdigest() == DATASET,
        "Wrong HumanEvalPlus file",
    )
    os.environ["HUMANEVAL_OVERRIDE_PATH"] = str(args.dataset.resolve())
    from evalplus.data import get_human_eval_plus
    from evalplus.evaluate import get_groundtruth

    metadata = importlib.metadata.distribution("evalplus").read_text("direct_url.json")
    require(
        metadata and json.loads(metadata)["vcs_info"]["commit_id"] == GRADER,
        "Install the pinned EvalPlus commit",
    )
    test = dict(
        task_id="smoke",
        entry_point="square",
        base_input=[[2]],
        plus_input=[[-3]],
        atol=0,
    )
    oracle = dict(base=[4], plus=[9], base_time=[0.001], plus_time=[0.001])
    checks = [
        score_problem((test, code, oracle))
        for code in ("def square(n): return n*n", "def square(n): return 4")
    ]
    require(
        pass_rates(checks)["base_passed"] == 2
        and pass_rates(checks)["plus_passed"] == 1,
        "Grader self-test failed",
    )
    if not args.solutions:
        print("Grader self-test passed")
        return
    tasks = get_human_eval_plus()
    rows = list(map(json.loads, args.solutions.read_bytes().splitlines()))
    ids = [f"HumanEval/{i}" for i in range(164)]
    require(
        [r["task_id"] for r in rows] == ids and set(tasks) == set(ids),
        "Need one ordered solution per task",
    )
    gt = get_groundtruth(tasks, DATASET, [])
    jobs = [(tasks[key], row["solution"], gt[key]) for key, row in zip(ids, rows)]
    with (
        futures.ProcessPoolExecutor(4) as pool,
        args.out.open("x", encoding="utf-8") as out,
    ):
        scores = []
        for row in pool.map(score_problem, jobs):
            scores.append(row)
            print(
                json.dumps(
                    {k: row[k] for k in ("task_id", "base", "plus")},
                    default=lambda x: x.tolist(),
                ),
                file=out,
                flush=True,
            )
    print(json.dumps(pass_rates(scores)))


if __name__ == "__main__":
    main()
