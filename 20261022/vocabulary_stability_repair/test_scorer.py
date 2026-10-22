"""DB/API接続なしで資料用辞書の境界条件を検査。"""
import unittest,json
from scorer import StableScorer,HERE
class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.s=StableScorer.__new__(StableScorer)
        self.s.concepts=json.loads((HERE/'concepts.json').read_text())
    def test_alias(self):
        self.assertEqual(self.s.v2('ETL')[0],self.s.v2('電子輸送層')[0])
    def test_unique(self):
        self.assertEqual(len(self.s.v2('ETLと電子輸送層、ETL')[1]),1)
    def test_longest(self):
        self.assertEqual([x['term'] for x in self.s.v2('電子輸送層')[1]],['電子輸送層'])
    def test_single_char(self):
        self.assertEqual(self.s.v2('鉛')[0],1)
    def test_boundaries(self):
        self.assertEqual(self.s.v2('snapshots')[0],0)
    def test_metadata(self):
        self.assertEqual(self.s.v2('Author(s ACS RSC 年度')[0],0)
    def test_unknown(self):
        self.assertEqual(self.s.v2('わかりません')[0],0)
    def test_negation_not_knowledge(self):
        # 語彙スコアだけでは正誤・知識量を決められないことを明示する回帰テスト。
        self.assertEqual(self.s.v2('励起子を理解している')[0],self.s.v2('励起子を理解していない')[0])
    def test_order(self):
        self.assertEqual(self.s.v2('電子と励起子')[0],self.s.v2('励起子と電子')[0])
if __name__=='__main__':unittest.main()
