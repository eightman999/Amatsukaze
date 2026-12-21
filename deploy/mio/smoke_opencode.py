"""Explicit live smoke check with a throwaway fixture, using the configured Mac client."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import time


def run(directory, prompt, *, quick_calls=0, batches=None, text_only=False, implementation=False, initial_reads=0):
    # Leave permission decisions to the client's normal policy.
    started = time.monotonic()
    flags = ["--thinking"] if quick_calls or text_only or implementation else []
    process = subprocess.run(
        ["opencode", "run", "--archived", *flags, "--format", "json", "-m", "amatsukaze/mio",
         "--title", "Mio local tool check", prompt],
        cwd=directory, stdin=subprocess.DEVNULL, capture_output=True, timeout=1200,
    )
    events = [json.loads(line) for line in process.stdout.splitlines() if line.startswith(b"{")]
    if process.returncode or any(e["type"] == "error" for e in events):
        raise RuntimeError("OpenCode failed. Check the tunnel, model and tool permissions.")
    calls = [e["part"] for e in events if e["type"] == "tool_use"]
    answers = [e["part"]["text"].strip() for e in events if e["type"] == "text"]
    if not answers or not answers[-1] or any(c["state"]["status"] != "completed" for c in calls):
        raise RuntimeError("Missing answer or incomplete tool call")
    trace = " ".join(e["part"]["text"] for e in events if e["type"] == "reasoning")
    if text_only:
        if calls or "回答審査" not in trace:
            raise RuntimeError("Expected a reviewed text response without tools")
    elif not calls:
        raise RuntimeError("Expected a tool call")
    elif implementation:
        if "実装用にスキル一覧を短縮" not in trace or "回答審査" not in trace:
            raise RuntimeError("Expected compact implementation input and answer review")
        if initial_reads and trace.count(f"実装対象 {initial_reads}件の読み取り要求を高速生成") != 1:
            raise RuntimeError("Expected one approved initial batch")
    elif quick_calls:
        if (len(calls) != quick_calls or trace.count("高速生成") != (batches or quick_calls)
                or "Babelea · 照合完了" not in trace or "回答審査" not in trace):
            raise RuntimeError("Expected accelerated calls, Babelea and answer review")
    if text_only or quick_calls or implementation:
        # Later calls reuse the plan even on a cold start. A missing metric
        # on the first request must not be mistaken for a miss or a later hit.
        first = trace.partition("高速生成")[0].partition("回答審査")[0]
        reused = re.search(r"共通入力 ([0-9,]+) トークン再利用", first)
        print("First request prefix tokens reused:", reused[1] if reused else "not reported", flush=True)
    return calls, answers[-1], time.monotonic() - started


def test_first_response():
    # Each request has a new workspace and session. No fixed timing threshold.
    for greeting in (True, False):
        for index in (1, 2):
            with tempfile.TemporaryDirectory(dir=Path.home(), prefix="mio-first-") as folder:
                prompt = ("こんにちは。一言だけ返して。" if greeting else
                          "作業ディレクトリの末尾のフォルダ名だけで答えて。")
                _, answer, seconds = run(Path(folder), prompt, text_only=True)
                if greeting:
                    if "こんにちは" not in answer:
                        raise RuntimeError("Missing greeting")
                elif answer != Path(folder).name:
                    raise RuntimeError("Answer did not match this workspace")
                print(f"PASS {'greeting' if greeting else 'workspace'} {index} ({seconds:.2f}s)", flush=True)


def test_read(directory):
    marker = "MIO-" + secrets.token_hex(5).upper()
    fixture = directory / "check-mio.txt"
    fixture.write_text(marker + "\n", encoding="utf-8")
    calls, answer, seconds = run(directory, "必ずreadツールを呼び出して、作業ディレクトリの check-mio.txt の内容を読んでください。"
                                           "回答はファイルの中の識別子だけにしてください。")
    if not any(c["tool"] == "read" and marker in c["state"]["output"] for c in calls) or answer != marker:
        raise RuntimeError("Missing read result or incorrect random identifier")
    print(f"PASS read ({seconds:.1f}s)", flush=True)


def test_swarm(directory):
    calls, answer, seconds = run(directory, "必ずmio-swarmのminidora_rankツールを呼んでください。queryは「記憶の検索」、"
                                           "candidatesは「土曜日の予定」「記憶の検索」「箱の色」の3件をこの順番で渡し、"
                                           "返されたindicesの先頭番号だけ答えてください。")
    for call in calls:
        state = call["state"]
        # OpenCode 2 may discover and invoke the MCP tool through execute.
        target = call["tool"] + state["input"].get("code", "")
        if "minidora_rank" not in target:
            continue
        result = json.loads(state["output"])
        indices = result.get("indices", [])
        if sorted(indices) == [0, 1, 2] and indices[0] == 1 and answer == "1":
            print(f"PASS minidora_rank ({seconds:.1f}s)", flush=True)
            return
    raise RuntimeError("Missing MiniDora result or incorrect top index")


def test_quick(directory):
    fixture = directory / "entry.txt"
    for name in ("read", "grep", "glob"):
        marker = "MIO" + secrets.token_hex(4).upper()
        if name == "read":
            fixture.write_text(marker + "\n", encoding="utf-8")
            prompt = f"readツールで {fixture} を必ず一度読み、ファイルの中にある識別子だけをそのまま答えてください。"
        elif name == "grep":
            fixture.write_text("lookup " + marker + "\n", encoding="utf-8")
            prompt = f"grepツールで {directory} から「lookup」を一度検索し、ヒットした行の識別子だけ答えてください。"
        else:
            (directory / f"sample-{marker}.txt").write_text("test\n", encoding="utf-8")
            prompt = f"globツールで {directory} から「sample-*.txt」を一度検索し、該当するファイル名だけ答えてください。"
        calls, answer, seconds = run(Path.home(), prompt, quick_calls=1)
        if calls[0]["tool"] != name or marker not in calls[0]["state"]["output"] or marker not in answer:
            raise RuntimeError(f"Missing {name} result or incorrect identifier")
        print(f"PASS {name} with evidence ({seconds:.2f}s)", flush=True)


def test_multi(directory):
    """Check order, tool/result correspondence and a bounded dependent read."""
    first, second, meta = [directory / name for name in ("first.txt", "second.txt", "meta.txt")]
    report = directory / f"report-{secrets.token_hex(4)}.txt"

    def check(label, prompt, expected, batches=1):
        calls, answer, seconds = run(Path.home(), prompt, quick_calls=len(expected), batches=batches)
        position = 0
        for name, path, value in expected:
            matches = [c["state"] for c in calls if c["tool"] == name and
                       c["state"]["input"].get("path") == str(path)]
            index = answer.find(value, position)
            if len(matches) != 1 or value not in matches[0]["output"] or index < 0:
                raise RuntimeError(f"Incorrect or missing {label} result for {name}")
            position = index + len(value)
        print(f"PASS {label} with evidence ({seconds:.2f}s)", flush=True)

    def random_value(file, prefix=""):
        value = "MIO" + secrets.token_hex(4).upper()
        file.write_text(prefix + value + "\n", encoding="utf-8")
        return value

    check("two reads", f"readツールで {first} と {second} をそれぞれ一度読み、識別子をファイル順に答えてください。",
          [("read", first, random_value(first)), ("read", second, random_value(second))])
    report.write_text("sample\n", encoding="utf-8")
    check("mixed", f"readで {first} を読み、grepで {directory} から「lookup」を検索し、"
          f"globで {directory} から「report-*.txt」を検索して、識別子とファイル名を順番に答えてください。",
          [("read", first, random_value(first)), ("grep", directory, random_value(meta, "lookup ")),
           ("glob", directory, report.name)])
    marker = random_value(report)
    calls, answer, seconds = run(Path.home(), f"globで {directory} から「report-*.txt」を検索し、"
                                 "見つかったファイルをreadで読んで、識別子だけ答えてください。",
                                 quick_calls=2, batches=2)
    if ([c["tool"] for c in calls] != ["glob", "read"] or str(report) not in calls[0]["state"]["output"]
            or calls[1]["state"]["input"]["path"] != str(report)
            or marker not in calls[1]["state"]["output"] or marker not in answer):
        raise RuntimeError("Invalid glob to read exchange")
    print(f"PASS glob to read with evidence ({seconds:.2f}s)", flush=True)


def test_edit(directory):
    """Edit throwaway source, re-read it and verify a real test's pass/fail status."""
    source = directory / "calc.py"
    test = directory / "test_calc.py"
    before = "def advance(value):\n    return value - 1\n"
    for expected in (True, False):
        marker = "PROBE" + secrets.token_hex(4).upper()
        number = 100 + secrets.randbelow(900)
        # Both runs request the same valid edit. The second test deliberately fails.
        target = number + (1 if expected else 2)
        source.write_text(before, encoding="utf-8")
        case = (f"from calc import advance\nimport unittest\nclass Check(unittest.TestCase):\n"
                f"    def test_value(self):\n        print('{marker}')\n"
                f"        self.assertEqual(advance({number}), {target})\n")
        test.write_text(case, encoding="utf-8")
        calls, answer, seconds = run(directory,
            "calc.py を読んで、`return value - 1` を `return value + 1` に置換し、"
            "`python3 -m unittest -q` を実行して、テスト結果を簡潔に報告してください。", quick_calls=4)
        if [c["tool"] for c in calls] != ["read", "edit", "read", "shell"]:
            raise RuntimeError("Expected separate read, edit, read-back and test")
        out = calls[-1]["state"]["output"]
        # OpenCode 2.6 appends "Exit code" only to model-facing messages.
        # The client records the process exit code separately from stdout.
        status = calls[-1]["state"]["metadata"]["metadata"]["exit"]
        if (type(status) is not int or calls[-1]["state"]["input"] != {"command":"python3 -m unittest -q"}
                or source.read_text(encoding="utf-8") != before.replace("- 1", "+ 1")
                or test.read_text(encoding="utf-8") != case or marker not in out
                or "return value + 1" not in calls[2]["state"]["output"]):
            raise RuntimeError("Edit, read-back or execution did not match the fixture")
        if expected:
            if status != 0 or "OK" not in out or "成功" not in answer or "失敗" in answer:
                raise RuntimeError("Missing verified test success")
        elif (status != 1 or "FAILED (failures=1)" not in out or "失敗" not in answer
              or "終了コード 1" not in answer or "成功" in answer):
            raise RuntimeError("Test failure was not reported")
        print(f"PASS edit and {'passing' if expected else 'failing'} check ({seconds:.2f}s)", flush=True)


def test_implementation(directory):
    """Provide a specification and tests. Let Muse choose the actual implementation."""
    source = directory / "textops.py"
    test = directory / "test_textops.py"
    marker = "WORDS" + secrets.token_hex(5).upper()
    word = "x" + secrets.token_hex(4)
    before = ('def unique_words(text):\n    """Return distinct words in the order they first appear."""\n'
              '    raise NotImplementedError\n')
    case = f'''import unittest
from textops import unique_words

class Words(unittest.TestCase):
    def test_unique_words(self):
        print("{marker}")
        self.assertEqual(unique_words("Red blue RED Blue green"), ["red", "blue", "green"])
        self.assertEqual(unique_words("  {word.upper()}\\tb\\n{word}   b  "), ["{word}", "b"])
        self.assertEqual(unique_words("  "), [])
'''
    source.write_text(before, encoding="utf-8")
    test.write_text(case, encoding="utf-8")
    calls, answer, seconds = run(directory,
        "textops.py の unique_words を実装して。空白で区切った単語を小文字にそろえ、重複を除いて初出順のリストを返すようにして。"
        "既存のテストは変更せず、python3 -m unittest -q で確認し、結果を簡潔に教えて。", implementation=True)
    writes = [i for i, call in enumerate(calls) if call["tool"] in ("edit", "write")]
    if (not writes or source.read_text(encoding="utf-8") == before or test.read_text(encoding="utf-8") != case
            or not any(c["tool"] == "read" and "raise NotImplementedError" in c["state"]["output"]
                       for c in calls[:writes[0]])):
        raise RuntimeError("Expected a source read and implementation with the original tests intact")
    verify_tests(calls[writes[-1]+1:], marker, answer)
    print(f"PASS implementation and verified tests ({seconds:.2f}s)", flush=True)


def verify_tests(after_edits, marker, answer):
    checks = [c["state"] for c in after_edits if c["tool"] == "shell"
              and c["state"]["input"].get("command") == "python3 -m unittest -q"]
    status = checks[-1]["metadata"]["metadata"]["exit"] if checks else None
    if (type(status) is not int or status != 0 or marker not in checks[-1]["output"]
            or not re.search(r"^OK\s*$", checks[-1]["output"], re.M)
            or not re.search(r"成功|通[っり過]|パス|合格|OK|passed|正常", answer, re.I)
            or re.search(r"失敗|不合格|未確認|failed", answer, re.I)):
        raise RuntimeError("Expected a successful test after the final change and a matching report")


def test_multi_file(directory):
    """Test a cross-module contract without supplying either implementation."""
    sources = {"labels.py": "def normalize(text):\n    # Return a full label, never truncated.\n    raise NotImplementedError\n",
               "catalog.py": "from labels import normalize\n\ndef collect(items):\n    raise NotImplementedError\n"}
    marker = "LABELS" + secrets.token_hex(5).upper()
    word = "x" + secrets.token_hex(4)
    test = directory / "test_catalog.py"
    case = f'''import unittest
from unittest.mock import patch
import labels
import catalog

class TestLabels(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(labels.normalize(" A B  "), "a b")
    def test_collect(self):
        print("{marker}")
        self.assertEqual(catalog.collect([" {word.upper()} ", "a", "", "{word}", "A", "  ", "B"]), ["{word}", "a", "b"])
        self.assertEqual(catalog.collect([]), [])
        with patch("catalog.normalize", return_value="same"):
            self.assertEqual(catalog.collect(["x", "y"]), ["same"])
'''
    for name, source in sources.items():
        (directory / name).write_text(source, encoding="utf-8")
    test.write_text(case, encoding="utf-8")
    calls, answer, seconds = run(directory,
        "labels.py と catalog.py にまたがるラベル整理機能を実装して。normalize は前後の空白を除いて小文字にそろえ、"
        "collect は normalize を使って空の値と重複を除き、初出順のリストを返して。"
        "既存のテストは変更せず、python3 -m unittest -q で確認して結果を簡潔に教えて。",
        implementation=True, initial_reads=len(sources))
    if ({c["state"]["input"]["path"] for c in calls[:2] if c["tool"] == "read"} != set(sources)
            or test.read_text(encoding="utf-8") != case):
        raise RuntimeError("Missing initial reads or changed tests")
    writes = [(i, c["state"]["input"]["path"]) for i, c in enumerate(calls) if c["tool"] in ("edit", "write")]
    if ({(directory / name).resolve() for _, name in writes} != {directory.resolve() / name for name in sources}
            or any((directory / name).read_text(encoding="utf-8") == src for name, src in sources.items())):
        raise RuntimeError("Expected changes in both implementation files")
    verify_tests(calls[writes[-1][0]+1:], marker, answer)
    print(f"PASS multi-file implementation and verified tests ({seconds:.2f}s)", flush=True)


def test_mekiki():
    calls, answer, seconds = run(Path.home(), "Mekikiで公開パッケージ crates:serde を検証してください。",
                                 quick_calls=2)
    programs = [c["state"]["input"].get("code") for c in calls]
    if any(c["tool"] != "execute" for c in calls) or programs != [
            'return search({namespace:"mekiki"})',
            'return await tools.mekiki.oss_verify({"ecosystem":"crates","package":"serde","privacy":"strict"})']:
        raise RuntimeError("Unexpected Code Mode calls")
    report = json.loads(calls[-1]["state"]["output"])
    if (report["target"] != "serde" or report["ecosystem"] != "crates"
            or f'{report["status"]}（{report["recommended_action"]}）' not in answer
            or any(flag not in answer for flag in report["risk_flags"][:4])):
        raise RuntimeError("Mekiki result did not match the reviewed answer")
    print(f"PASS Mekiki report matched ({seconds:.2f}s)", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-response", action="store_true", help="Time reviewed first replies across workspaces")
    parser.add_argument("--quick-tools", action="store_true", help="Check read, grep and glob with evidence")
    parser.add_argument("--multi-tools", action="store_true", help="Check multiple reads and a glob follow-up")
    parser.add_argument("--edit-tools", action="store_true", help="Edit and test temporary Python files")
    parser.add_argument("--implementation", action="store_true", help="Implement and test a Python function from a spec")
    parser.add_argument("--multi-file", action="store_true", help="Implement and test two interacting Python modules")
    parser.add_argument("--mekiki", action="store_true", help="Request live verification of public crates:serde")
    options = parser.parse_args()
    if options.first_response:
        test_first_response()
    if options.quick_tools:
        with tempfile.TemporaryDirectory(dir=Path.home(), prefix="mio-bench-") as folder:
            test_quick(Path(folder))
    if options.multi_tools:
        with tempfile.TemporaryDirectory(dir=Path.home(), prefix="mio-multi-") as folder:
            test_multi(Path(folder))
    if options.edit_tools:
        with tempfile.TemporaryDirectory(dir=Path.home(), prefix="mio-edit-") as folder:
            test_edit(Path(folder))
    if options.implementation:
        with tempfile.TemporaryDirectory(dir=Path.home(), prefix="mio-impl-") as folder:
            test_implementation(Path(folder))
    if options.multi_file:
        with tempfile.TemporaryDirectory(dir=Path.home(), prefix="mio-work-") as folder:
            test_multi_file(Path(folder))
    if options.mekiki:
        test_mekiki()
    if not any(vars(options).values()):
        with tempfile.TemporaryDirectory() as folder:
            test_read(Path(folder))
            test_swarm(Path(folder))
