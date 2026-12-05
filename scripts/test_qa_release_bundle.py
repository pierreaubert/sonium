"""Exercise the release bundler with controlled case producers."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET

from qa_result_policy import RELEASE_BUNDLE_PATHS, _publish_release_files


class ReleaseEvidenceTest(unittest.TestCase):
    def test_rerun_rejects_incomplete_or_stale_evidence(self):
        real_just = shutil.which("just")
        real_git = shutil.which("git")
        if not real_just or not real_git or os.name == "nt":
            self.skipTest("the fixture requires just, git and executable POSIX scripts")
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp)
            recipe = (root / "Justfile").read_text().split("qa-release-evidence:\n", 1)[1].split("\n[group(", 1)[0]
            (fixture / "Justfile").write_text("qa-release-evidence:\n" + recipe)
            (fixture / "scripts").symlink_to(root / "scripts", target_is_directory=True)
            binaries = fixture / "bin"
            binaries.mkdir()
            (binaries / "just").write_text("""#!/usr/bin/env python3
import json, os, pathlib, subprocess, time
folder = pathlib.Path(os.environ["SONIUM_QA_RESULT_DIR"])
mode = os.environ["FIXTURE_MODE"]
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
if mode == "source_change":
    pathlib.Path("source.rs").write_text("changed while gate was running")
if mode == "slow":
    pathlib.Path("slow-started").write_text("started")
    for _ in range(100):
        if pathlib.Path("allow-slow").exists():
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("test did not release the competing producer")
for name in ("a", "b"):
    if name == "b" and mode == "missing":
        continue
    record = {"schema_version": 1, "case_id": name, "status": "passed",
              "metrics": {"error": 0.01}, "thresholds": {"error": 0.1}, "threshold_directions": {"error": "maximum"},
              "git_sha":revision, "environment":{"run_id":os.environ["SONIUM_QA_RUN_ID"],"runner_machine":"x86_64", "reference_checksum_source":"producer"},
              "evidence":{"reference_checksum":"sha256:" + "7" * 64}}
    if name == "b":
        record.update(requested_backend="cpu-native-x86_64", actual_backend="cpu-native-x86_64")
        record["backend_outcomes"] = [{"backend": "cpu-native-x86_64", "status": "passed"}]
        artifact = pathlib.Path(os.environ["SONIUM_OUTPUT_DIR"]) / "nested" / "b.txt"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(mode)
        record["artifacts"] = ["nested/b.txt"]
        if mode == "artifact_alias":
            (artifact.parent / "alias.txt").symlink_to("b.txt")
            record["artifacts"] = ["nested/alias.txt"]
        elif mode == "wrong_machine":
            record["environment"]["runner_machine"] = "aarch64"
        elif mode == "malformed":
            record["runtime"] = {"counts": ["not", "a", "mapping"]}
            record["evidence"] = ["not", "evidence"]
        elif mode == "malformed_artifacts":
            record["artifacts"] = 42
        if mode == "skip":
            record["status"] = "skipped"
            record["skip_reason"] = "reference unavailable"
        elif mode == "stale":
            record["evidence"]["reference_checksum"] = "previous"
        elif mode == "manifest_copy":
            record["environment"]["reference_checksum_source"] = "manifest"
        elif mode == "duplicate":
            record["case_id"] = "a"
        elif mode == "measurement":
            record["metrics"] = {}
        elif mode == "fallback":
            record.update(requested_backend="cuda",actual_backend="cpu")
    (folder / (name + ".json")).write_text("{" if name == "b" and mode == "truncated" else json.dumps(record))
""")
            (binaries / "just").chmod(0o755)
            manifest = fixture / "crates/sonium-qa/validation-manifest.toml"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("".join(
                f'[[case]]\nid="{name}"\nbin="test"\ntier="physics-gate"\nrequired_hardware="{hardware}"\n'
                f'reference_checksum="sha256:{"7"*64}"\n'
                for name, hardware in (("a", "cpu"), ("b", "native-x86_64"))
            ))
            source = fixture / "source.rs"
            source.write_text("original exact source")
            (fixture / ".gitignore").write_text("slow-started\nallow-slow\nruntime/\ntarget/\n")
            for git_args in (
                ["init", "-q"], ["add", "."],
                ["-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixture"],
            ):
                subprocess.run([real_git, *git_args], cwd=fixture, check=True, capture_output=True)
            runtime = fixture / "runtime"
            runtime.mkdir()
            bundle = fixture / "bundle"
            bundle.mkdir()
            # Legacy real directories are moved aside, and unrelated output
            # keeps exactly its original path and bytes.
            (bundle / "unrelated.txt").write_text("user data")
            (bundle / "cases").mkdir()
            (bundle / "cases" / "unrelated.txt").write_text("legacy user data")
            (bundle / "release-evidence.json").write_text(json.dumps({
                "schema": "sonium-qa-release-evidence/v1",
            }))
            modes = (
                "clean", "missing", "skip", "stale", "manifest_copy", "duplicate",
                "truncated", "measurement", "fallback", "wrong_machine", "malformed",
                "malformed_artifacts", "artifact_alias", "dirty", "untracked", "source_change", "clean",
            )
            clean_fingerprint = None
            untracked = fixture / "support.rs"
            for mode in modes:
                with self.subTest(mode=mode):
                    source.write_text("dirty actual source" if mode == "dirty" else "original exact source")
                    if mode == "untracked":
                        untracked.write_text("untracked solver source")
                    else:
                        untracked.unlink(missing_ok=True)
                    env = {**os.environ, "FIXTURE_MODE": mode, "SONIUM_QA_EVIDENCE_DIR": str(bundle),
                           "PATH": str(binaries) + os.pathsep + os.environ["PATH"], "XDG_RUNTIME_DIR": str(runtime)}
                    run = subprocess.run([real_just, "qa-release-evidence"], cwd=fixture,
                                         env=env, capture_output=True, text=True)
                    report = json.loads((bundle / "release-evidence.json").read_text())
                    passed = mode in {"clean", "artifact_alias", "dirty", "untracked"}
                    self.assertEqual(run.returncode == 0, passed, run.stderr)
                    self.assertEqual(report["status"], "passed" if passed else "failed")
                    workspace_source = report["workspace_source"]
                    self.assertEqual(workspace_source["changed"], mode == "source_change")
                    initial_source = workspace_source["initial"]
                    self.assertEqual(initial_source["dirty"], mode in {"dirty", "untracked"})
                    self.assertEqual(initial_source["git_sha"], report["git_sha"])
                    if mode == "clean":
                        clean_fingerprint = initial_source["fingerprint"]
                    if mode in {"dirty", "untracked"}:
                        self.assertNotEqual(initial_source["fingerprint"], clean_fingerprint)
                        self.assertEqual(initial_source, workspace_source["final"])
                    if mode == "source_change":
                        self.assertIn("workspace inputs changed", " ".join(report["source_errors"]))
                        self.assertTrue(workspace_source["final"]["dirty"])
                    junit = ET.parse(bundle / "release-evidence.junit.xml").getroot()
                    self.assertEqual(int(junit.get("failures")), len(junit.findall(".//failure")))
                    self.assertEqual((bundle / "validation-manifest.toml").read_bytes(), manifest.read_bytes())
                    self.assert_valid_checksums(bundle)
                    for name in RELEASE_BUNDLE_PATHS:
                        self.assertFalse((bundle / name).is_symlink(), name)
                    self.assertEqual((bundle / "unrelated.txt").read_text(), "user data")
                    if mode == "missing":
                        self.assertEqual(report["missing_required_cases"], ["b"])
                        self.assertNotIn("cases/b.json", report["artifact_checksums"])
                        self.assertFalse((bundle / "cases" / "b.json").exists())
                        self.assertFalse((bundle / "artifacts" / "nested" / "b.txt").exists())
                    if mode == "artifact_alias":
                        alias = bundle / "artifacts" / "nested" / "alias.txt"
                        self.assertEqual(alias.read_text(), "artifact_alias")
                        self.assertFalse((alias.parent / "b.txt").exists())
                    if mode == "wrong_machine":
                        self.assertIn("runner_machine", [error["field"] for error in report["evidence_errors"]])
                    if mode in {"malformed", "malformed_artifacts", "truncated"}:
                        self.assertEqual(report["nonpassing_required_cases"], ["b"])

            external = fixture / "target" / "sonium-qa-accelerators"
            platform = fixture / "target" / "sonium-avx512-evidence"
            for path in (external / "nvidia-cuda", external / "native-x86_64", platform,
                         fixture / "target" / "sonium-windows-x86-evidence"):
                path.mkdir(parents=True)
            required = {**env, "FIXTURE_MODE": "clean", "SONIUM_REQUIRE_ACCELERATOR_EVIDENCE": "1"}
            empty = subprocess.run([real_just, "qa-release-evidence"], cwd=fixture,
                                   env=required, capture_output=True, text=True)
            self.assertEqual(empty.returncode, 1, empty.stderr)
            report = json.loads((bundle / "release-evidence.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertTrue(any("accelerator-evidence.json" in e for e in report["artifact_errors"]))
            self.assertTrue(any("provenance.json" in e for e in report["artifact_errors"]))
            (platform / "outside.json").symlink_to(source)
            unsafe = subprocess.run([real_just, "qa-release-evidence"], cwd=fixture, env=env,
                                    capture_output=True, text=True)
            self.assertEqual(unsafe.returncode, 1, unsafe.stderr)
            report = json.loads((bundle / "release-evidence.json").read_text())
            self.assertTrue(any("unsafe external evidence path" in e for e in report["artifact_errors"]))
            self.assertFalse((bundle / "platform" / "avx512" / "outside.json").exists())
            (platform / "outside.json").unlink()

            backup = list((bundle.parent / ".bundle-qa-release-history").glob("previous-*/cases/unrelated.txt"))
            self.assertEqual([path.read_text() for path in backup], ["legacy user data"])
            self.assertFalse((bundle / ".bundle-qa-release-history").exists())
            command = [real_just, "qa-release-evidence"]
            with subprocess.Popen(command, cwd=fixture, env={**env, "FIXTURE_MODE": "slow"},
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as slow:
                for _ in range(100):
                    if (fixture / "slow-started").exists():
                        break
                    time.sleep(0.01)
                self.assertTrue((fixture / "slow-started").exists())
                self.assertIsNone(slow.poll())
                fast = subprocess.run(command, cwd=fixture, env={**env, "FIXTURE_MODE": "missing"},
                                      capture_output=True, text=True)
                self.assertEqual(fast.returncode, 1, fast.stderr)
                self.assert_valid_checksums(bundle)
                self.assertFalse((bundle / "cases" / "b.json").exists())
                (fixture / "allow-slow").touch()
                stdout, stderr = slow.communicate(timeout=10)
                self.assertEqual(slow.returncode, 0, stdout + stderr)
            self.assert_valid_checksums(bundle)
            final_report = json.loads((bundle / "release-evidence.json").read_text())
            available = (bundle / "cases" / "b.json").exists()
            self.assertEqual(available, final_report["status"] == "passed")
            self.assertEqual(available, (bundle / "artifacts" / "nested" / "b.txt").exists())

    def test_interrupted_publication_withdraws_pass_and_recovers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "output"
            ready = root / "ready"
            versions = root / "versions"
            for path in (output, ready, versions):
                path.mkdir()
            reports = {
                status: json.dumps({"schema": "sonium-qa-release-evidence/v1", "status": status})
                for status in ("passed", "failed")
            }
            (output / "release-evidence.json").write_text(reports["passed"])
            (output / "cases").mkdir()
            (output / "cases" / "old.json").write_text("old")
            (output / "unrelated.txt").write_text("user data")
            (ready / "validation-manifest.toml").write_text("manifest")
            with self.assertRaises(FileNotFoundError):
                _publish_release_files(output, ready, versions)
            self.assertFalse((output / "release-evidence.json").exists())
            self.assertFalse((output / "cases" / "old.json").exists())
            self.assertEqual((output / "validation-manifest.toml").read_text(), "manifest")
            self.assertTrue((versions / "publication-in-progress").is_file())
            preserved = next(versions.glob("previous-*/release-evidence.json"))
            self.assertEqual(preserved.read_text(), reports["passed"])
            self.assertEqual((preserved.parent / "cases" / "old.json").read_text(), "old")

            for name in RELEASE_BUNDLE_PATHS:
                path = ready / name
                if name in {"cases", "artifacts", "accelerators", "platform"}:
                    path.mkdir()
                else:
                    path.write_text(reports["failed"] if name == "release-evidence.json" else name)
            _publish_release_files(output, ready, versions)
            self.assertEqual((output / "release-evidence.json").read_text(), reports["failed"])
            self.assertFalse((output / "cases" / "old.json").exists())
            self.assertEqual((output / "unrelated.txt").read_text(), "user data")
            self.assertFalse((versions / "publication-in-progress").exists())
            recovered = next(versions.glob("interrupted-*/validation-manifest.toml"))
            self.assertEqual(recovered.read_text(), "manifest")

    def assert_valid_checksums(self, bundle):
        entries = (bundle / "checksums.sha256").read_text().splitlines()
        self.assertIn("validation-manifest.toml", [line.split("  ", 1)[1] for line in entries])
        for line in entries:
            digest, relative = line.split("  ", 1)
            self.assertEqual(hashlib.sha256((bundle / relative).read_bytes()).hexdigest(), digest, relative)
