# ▶️ analysis_v3/turn_labels_claude.py（2026-11-17）
# - 本実験（instance_v3、完了者 31 人・299 発話）の発話の種類。Claude（この分析をした AI）が、発話と直前の応答を読んで判定した
#   （実験中の参加者がいたため、共有 LLM を使う analysis_v2/llm_classify.py は使っていない）
# - 基準は analysis_v2/README.md の 5 種類（new・term・rephrase・deepen・other）。次の 2 点だけ変えた
#   1. term：直前の応答だけでなく、同じ質問の時間（chat1／chat2）のそれまでの応答に出てきた語の意味を尋ねたものも含める
#   2. test：テストの答え・出題内容を聞く、テストの問題文を貼り付けるなど、テストを解くための発話（README では other か new）
#      ほかに repeat（直前とほぼ同じ質問を送り直したもの）を other とは分けた
# - 再質問（無駄な対話）= term + rephrase（README と同じ）
# - 注意：判定する人に条件は伏せていない（参加者番号の奇数・偶数で条件が分かる）。人による判定（analysis_v2 の手順）で確かめること
# - 値：exchange_id → (label, def_q)。def_q = 専門語の意味を尋ねた発話（term でなくても、chat2 の最初で 1回目に出た語を尋ねたものなど）
LABELS = {
    # P001
    1: ("new", 0), 2: ("deepen", 0), 3: ("new", 0),
    # P002
    6: ("new", 0), 13: ("new", 0), 19: ("rephrase", 0), 25: ("term", 1), 41: ("rephrase", 0), 50: ("term", 1), 60: ("new", 0),
    97: ("new", 0), 111: ("new", 0),
    # P003
    7: ("new", 0), 14: ("deepen", 0), 20: ("deepen", 0), 32: ("deepen", 0), 52: ("new", 0), 59: ("new", 0),
    96: ("test", 0), 103: ("new", 0), 112: ("new", 0), 119: ("new", 0), 123: ("deepen", 0), 127: ("deepen", 0),
    # P004
    4: ("new", 0), 5: ("deepen", 0), 11: ("deepen", 0), 17: ("new", 0), 24: ("rephrase", 0), 35: ("term", 1), 45: ("term", 1),
    71: ("new", 0), 79: ("term", 1), 82: ("deepen", 0), 90: ("rephrase", 0), 95: ("deepen", 0), 104: ("rephrase", 0),
    # P005
    16: ("new", 0), 23: ("deepen", 0), 34: ("rephrase", 0), 49: ("new", 0), 57: ("term", 1), 63: ("rephrase", 0), 68: ("new", 0),
    72: ("new", 0), 85: ("new", 0), 88: ("deepen", 0), 94: ("deepen", 0), 99: ("deepen", 0), 106: ("rephrase", 0), 113: ("new", 0),
    120: ("deepen", 0), 126: ("deepen", 0), 128: ("new", 0), 130: ("deepen", 0), 133: ("deepen", 0), 140: ("new", 0),
    # P006
    10: ("new", 0), 22: ("deepen", 0), 29: ("term", 1), 39: ("new", 0), 51: ("term", 1), 56: ("rephrase", 0), 67: ("rephrase", 0),
    81: ("new", 0), 86: ("test", 0), 91: ("deepen", 0), 101: ("test", 0), 109: ("deepen", 0), 121: ("test", 0), 125: ("new", 0),
    129: ("deepen", 0), 132: ("test", 0), 135: ("deepen", 0), 144: ("test", 0),
    # P007
    8: ("new", 0), 12: ("test", 0), 18: ("test", 0), 27: ("deepen", 0), 44: ("test", 0), 53: ("test", 0), 100: ("test", 0),
    105: ("term", 1), 116: ("test", 0), 122: ("test", 0),
    # P009
    15: ("new", 0), 28: ("deepen", 0), 38: ("deepen", 0), 55: ("rephrase", 0), 62: ("new", 0), 70: ("new", 0), 93: ("new", 1),
    102: ("test", 0), 107: ("rephrase", 0), 115: ("test", 0),
    # P010
    9: ("new", 0), 30: ("deepen", 0), 42: ("new", 0), 64: ("other", 0), 77: ("new", 0),
    # P011
    21: ("new", 0), 26: ("new", 0), 33: ("new", 0), 37: ("deepen", 0), 48: ("deepen", 0), 58: ("deepen", 0), 66: ("other", 0),
    69: ("other", 0), 73: ("other", 0), 74: ("other", 0), 75: ("other", 0), 83: ("test", 0), 84: ("test", 0), 87: ("new", 1),
    89: ("test", 0), 92: ("deepen", 0),
    # P012
    31: ("new", 0), 54: ("repeat", 0), 65: ("rephrase", 0), 76: ("deepen", 0), 98: ("new", 0), 108: ("new", 0), 114: ("deepen", 0),
    # P013
    36: ("new", 0), 43: ("new", 0), 47: ("new", 0), 110: ("new", 1), 117: ("new", 0), 124: ("repeat", 0),
    # P015
    40: ("new", 0), 46: ("test", 0), 61: ("new", 0), 78: ("other", 0), 80: ("other", 0),
    # P018
    131: ("other", 0), 136: ("new", 0), 143: ("new", 0), 150: ("other", 0), 162: ("rephrase", 0), 167: ("new", 0), 179: ("new", 0),
    182: ("new", 0), 184: ("new", 0),
    # P019
    134: ("new", 0), 141: ("deepen", 0), 151: ("deepen", 0), 157: ("deepen", 0), 164: ("new", 0), 170: ("deepen", 0), 180: ("new", 0),
    186: ("new", 0), 188: ("deepen", 0), 196: ("deepen", 0),
    # P020
    142: ("new", 0), 152: ("new", 0), 163: ("new", 0), 166: ("repeat", 0),
    # P021
    139: ("new", 0), 148: ("deepen", 0), 158: ("deepen", 0), 173: ("new", 0), 201: ("new", 0), 205: ("new", 0), 206: ("new", 0),
    209: ("new", 0), 214: ("new", 0), 220: ("test", 0),
    # P022
    137: ("new", 0), 145: ("rephrase", 0), 153: ("deepen", 0), 156: ("term", 1), 159: ("rephrase", 1), 165: ("deepen", 0),
    171: ("term", 1), 172: ("rephrase", 0), 175: ("deepen", 0), 192: ("new", 0), 193: ("new", 0), 199: ("test", 0), 203: ("new", 0),
    212: ("rephrase", 0), 217: ("new", 0),
    # P023
    138: ("new", 0), 149: ("new", 0), 154: ("new", 0), 160: ("new", 0), 169: ("term", 1), 174: ("rephrase", 0), 204: ("new", 0),
    219: ("new", 0),
    # P024
    146: ("new", 0), 155: ("other", 0), 161: ("new", 0), 168: ("new", 0), 176: ("new", 0), 197: ("new", 0), 207: ("new", 0),
    # P025
    178: ("new", 0), 181: ("new", 0), 185: ("other", 0), 189: ("other", 0), 191: ("other", 0), 194: ("other", 0), 198: ("other", 0),
    202: ("new", 0), 208: ("new", 0), 211: ("new", 0), 215: ("new", 0), 218: ("rephrase", 0),
    # P028
    222: ("new", 0), 225: ("new", 0), 233: ("test", 0), 237: ("term", 1), 244: ("term", 1), 249: ("term", 1), 267: ("new", 1),
    275: ("new", 1), 279: ("term", 1), 282: ("term", 1), 288: ("rephrase", 0),
    # P030
    229: ("new", 0), 234: ("new", 0), 241: ("deepen", 0), 245: ("deepen", 0), 250: ("deepen", 0), 253: ("term", 1), 254: ("term", 1),
    259: ("rephrase", 0), 268: ("new", 0), 291: ("new", 0), 302: ("rephrase", 1), 317: ("test", 0), 323: ("new", 0),
    # P031
    227: ("new", 0), 231: ("deepen", 0), 239: ("deepen", 0), 248: ("new", 0), 256: ("new", 0), 321: ("new", 0), 327: ("deepen", 0),
    # P033
    224: ("new", 0), 226: ("deepen", 0), 230: ("deepen", 0), 235: ("new", 0), 238: ("rephrase", 0), 246: ("deepen", 0),
    251: ("deepen", 0), 255: ("deepen", 0), 257: ("new", 0), 260: ("deepen", 0), 285: ("new", 1), 296: ("new", 0), 304: ("deepen", 0),
    318: ("new", 0),
    # P034
    243: ("new", 0), 252: ("new", 0), 261: ("term", 1), 286: ("deepen", 0), 326: ("test", 0), 328: ("test", 0), 329: ("test", 0),
    330: ("test", 0),
    # P049
    336: ("new", 0),
    # P050
    332: ("new", 0), 333: ("new", 0), 340: ("new", 0), 347: ("deepen", 0), 365: ("new", 0),
    # P052
    331: ("new", 0), 335: ("new", 0), 338: ("term", 1), 343: ("term", 1), 346: ("term", 1), 350: ("new", 0), 355: ("deepen", 0),
    358: ("new", 0), 369: ("new", 0), 370: ("deepen", 0),
    # P053
    337: ("new", 0), 341: ("deepen", 0), 342: ("deepen", 0), 345: ("rephrase", 0), 349: ("new", 0), 352: ("new", 0), 356: ("other", 0),
    357: ("test", 0), 362: ("new", 0), 374: ("rephrase", 0),
    # P055
    348: ("new", 0), 351: ("deepen", 0), 354: ("deepen", 0), 359: ("new", 0), 361: ("deepen", 0), 364: ("new", 0), 366: ("deepen", 0),
    368: ("deepen", 0), 375: ("new", 0), 376: ("new", 0), 377: ("deepen", 0),
}
REQUESTION = {"term", "rephrase"}
