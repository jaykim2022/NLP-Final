import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoTokenizer
from common import *

tok = AutoTokenizer.from_pretrained(MODELS['160m'])
cases = [(48731, 9205), (123456789, 12), (1234, 5678), (999, 1), (1234567, 89)]
for a, b in cases:
    print(f'--- {a} + {b} = {a + b}')
    for f in FORMATS:
        p = fmt_input(a, b, f)
        print(f'{f:8s}', tok.convert_ids_to_tokens(tok(p, add_special_tokens=False)['input_ids']),
              '| mis =', misalignment_scores(tok, [a], [b], f)[0])
    print('answer  ', tok.convert_ids_to_tokens(tok(fmt_answer(a + b), add_special_tokens=False)['input_ids']))