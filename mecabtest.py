import MeCab
_tagger = MeCab.Tagger("-r /etc/mecabrc -Ochasen")
print(_tagger.parse("この仕組みはとても便利ですね。"))
