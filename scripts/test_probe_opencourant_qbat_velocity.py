"""Protect pinned constant provenance against numerical or preprocessing changes."""
import unittest
from probe_opencourant_qbat_velocity import constant_provenance


class ConstantProvenanceTests(unittest.TestCase):
    def test_only_fixed_form_copyright_header_can_differ(self):
        source=b"Copyright> Original\n      MODULE CONSTANT_MOD\n      REAL X\n      END\n"
        built=source.replace(b"Copyright> Original",b"Copyright> Fork\nCopyright> Attribution")
        result=constant_provenance(source,built)
        self.assertTrue(result["executable_payload_identical"])
        self.assertTrue(result["copyright_header_only_difference"])
        self.assertNotEqual(result["pinned_source_sha256"],result["build_source_sha256"])

    def test_numerical_preprocessor_and_omp_changes_are_rejected(self):
        source=b"Copyright> Original\n#define MYREAL8\n      X=2000.\nC$OMP SIMD\n"
        for changed in [source.replace(b"2000.",b"2."),source.replace(b"MYREAL8",b"MYREAL4"),
                        source.replace(b"C$OMP SIMD",b"C$OMP PARALLEL")]:
            with self.subTest(changed=changed):
                with self.assertRaises(ValueError):
                    constant_provenance(source,changed)

    def test_other_comments_and_line_endings_are_not_normalized(self):
        source=b"C unrelated comment\n      X=2000.\n"
        for changed in [source.replace(b"unrelated",b"another"),source.replace(b"\n",b"\r\n")]:
            with self.assertRaises(ValueError):
                constant_provenance(source,changed)


if __name__=="__main__":
    unittest.main()
