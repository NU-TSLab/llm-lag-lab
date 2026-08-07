import unittest
from build_improved_tree_db import classify,section_key

class ClassificationTests(unittest.TestCase):
 def test_purpose(self):
  self.assertEqual(classify('目的','本研究では効率向上を目的とする。',1)[0],'目的')
 def test_fabrication(self):
  self.assertEqual(classify('Fabrication','The film was deposited and annealed.',3)[0],'作製')
 def test_results(self):
  self.assertEqual(classify('Results','The efficiency results are shown.',2)[0],'結果')
 def test_fallback(self):
  self.assertEqual(classify('','unmatched prose xyz',3)[0],'専門詳細')
 def test_section_fallback(self):
  self.assertEqual(section_key('',4),'__unheaded_page_4')

if __name__=='__main__': unittest.main()
