import unittest
from study import DISGUISES, normalise, normalise_recursive

class Tests(unittest.TestCase):
    def test_reversible_disguises(self):
        q = "select colour from paint where id = 1"
        for name, disguise in DISGUISES.items():
            if name not in ("double_url", "split_keyword", "exec_comment"):
                self.assertEqual(normalise(disguise(q)), q, name)

    def test_double_encoding_is_not_fully_decoded(self):
        self.assertNotEqual(normalise(DISGUISES["double_url"]("a b")), "a b")

    def test_recursive_decoding_reverses_double_encoding(self):
        q = "select colour from paint where id = 1"
        self.assertEqual(normalise_recursive(DISGUISES["double_url"](q)), q)

    def test_unseen_disguises_still_get_through(self):
        q = "union select 1"
        for name in ("split_keyword", "exec_comment"):
            self.assertNotEqual(normalise_recursive(DISGUISES[name](q)), q, name)

if __name__ == "__main__":
    unittest.main()
