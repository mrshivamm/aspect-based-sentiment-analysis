import unittest
import tempfile
from helpers import parse_aspects,target_present,load_metadata
class Tests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_aspects(' pizza, service, pizza '),['pizza','service'])
        with self.assertRaises(ValueError): parse_aspects('  ')
    def test_target(self):
        self.assertTrue(target_present('Pizza and SERVICE','service'))
        self.assertFalse(target_present('services','service'))
    def test_missing(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError): load_metadata(d)
if __name__=='__main__': unittest.main()
