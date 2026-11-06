"""Reject executable changes when auditing compiled CDT3 dependencies."""
import unittest

from probe_ams_timestep import source_provenance


class ProvenanceTests(unittest.TestCase):
    def test_only_fixed_and_free_form_copyright_comments_may_change(self):
        code = b"      STI=STI+SCALE\n"
        a = b"Copyright> old\n       !Copyright> old\n" + code
        b = b"Copyright> new\n!Copyright> new\n       !Copyright> more\n" + code
        self.assertTrue(source_provenance(a, b)["executable_payload_identical"])

    def test_changed_coefficients_and_removed_code_are_rejected(self):
        for changed in [b"      STI=STI+2*SCALE\n", b""]:
            with self.assertRaises(ValueError):
                source_provenance(b"      STI=STI+SCALE\n", changed)

    def test_inline_comments_cannot_hide_executable_changes(self):
        with self.assertRaises(ValueError):
            source_provenance(b"      STI=1 !Copyright> note\n",
                              b"      STI=2 !Copyright> note\n")


if __name__ == "__main__":
    unittest.main()
