from bertalign import Bertalign
from comet import load_from_checkpoint
import sacrebleu
import json
import re
from wtpsplit import SaT

src_lang = "en"
tgt_lang = "zh"
file_path = ""
file_lines = open(file_path,"r").readlines()

bleu_sys = []
bleu_ref = [[]]


sat = SaT("sat-3l")
sat.half().to("cuda")

lang_dic = {
    "German":"de",
    "English":"en",
    "Chinese":"zh",
    "French":"fr",
    "Russian":"ru",
    "Spanish":"es",
    "Italian":"it",
    "Dutch":"nl"
}

# def detect_src(text):
#     match = re.search(r'Translate this document from\s+(\w+)\s+into\s+(\w+)', text)
#     from_lang = match.group(1)
#     return lang_dic[from_lang]


# def detect_tgt(text):
#     match = re.search(r'Translate this document from\s+(\w+)\s+into\s+(\w+)', text)
#     into_lang = match.group(2)
#     return lang_dic[into_lang]

def compute_overlap(indices1, indices2):
    """
    计算两个索引列表的重叠比例。

    参数：
        indices1: List[int]
        indices2: List[int]

    返回：
        float，重叠比例。
    """
    set1 = set(indices1)
    set2 = set(indices2)
    intersection = set1 & set2
    union = set1 | set2
    if not union:
        return 0.0
    return len(intersection) / len(union)

def merge_alignments_with_overlap(align1, align2, overlap_threshold=0.5):
    """
    合并两组对齐结果，处理源句索引部分重叠的情况。

    参数：
        align1: List[Tuple[List[int], List[int]]]，源句与假设句的对齐。
        align2: List[Tuple[List[int], List[int]]]，源句与参考句的对齐。
        overlap_threshold: float，源句索引重叠的最小比例阈值。

    返回：
        List[Tuple[List[int], List[int], List[int]]]，合并后的三元组对齐结果。
    """
    merged = []
    used_align2 = set()

    for idx1, (src1, hyp) in enumerate(align1):
        best_match = None
        best_overlap = 0.0
        for idx2, (src2, ref) in enumerate(align2):
            if idx2 in used_align2:
                continue
            overlap = compute_overlap(src1, src2)
            if overlap > best_overlap:
                best_overlap = overlap
                best_match = (idx2, src2, ref)
        if best_overlap >= overlap_threshold and best_match:
            idx2, src2, ref = best_match
            merged_src = sorted(set(src1) | set(src2))
            merged.append((merged_src, hyp, ref))
            used_align2.add(idx2)
        else:
            merged.append((src1, hyp, []))

    # 处理未匹配的 align2 项
    for idx2, (src2, ref) in enumerate(align2):
        if idx2 not in used_align2:
            merged.append((src2, [], ref))

    return merged

def extract(input_text):
    pattern = r"'''(.*?)'''"
    result = re.search(pattern, input_text, re.DOTALL)
    if result:
        return result.group(1).strip()
    else:
        return input_text
    
d_comet_items = []
def split_sents(text):
    sent_list = sat.split(text)
    sent_list = [sent.strip() for sent in sent_list if len(sent.strip()) > 0]
    return sent_list
n_to_1_num = 0
_1_to_n_num = 0
n_to_n_num = 0
_0_to_n_num = 0
n_to_0_num = 0
_1_to_0_num = 0
_0_to_1_num = 0
_1_to_1_num = 0
total_num = 0
for file_line in file_lines:

    file_json = json.loads(file_line)
    src = extract(file_json["prompt"])
    tgt = extract(file_json["predict"])
    ref = extract(file_json["label"])
    bleu_sys.append(tgt)
    bleu_ref[0].append(ref)
    src = split_sents(src)
    tgt = split_sents(tgt)

    aligner1 = Bertalign(src, tgt, src_lang=src_lang, tgt_lang=tgt_lang, is_split=True, quiet=True)
    align_src_tgt = aligner1.align_sents()
    for src_bead, tgt_bead in alignments:
        if len(src_bead) == 0 and len(tgt_bead) > 1:
            _0_to_n_num += 1
        elif len(src_bead) > 1 and len(tgt_bead) == 0:
            n_to_0_num += 1
        elif len(src_bead) == 0 and len(tgt_bead) == 1:
            _1_to_0_num += 1
        elif len(src_bead) == 1 and len(tgt_bead) == 0:
            _0_to_1_num += 1
        elif len(src_bead) == 1 and len(tgt_bead) == 1:
            _1_to_1_num += 1
        elif len(src_bead) == 1 and len(tgt_bead) > 1:
            _1_to_n_num += 1
        elif len(src_bead) > 1 and len(tgt_bead) == 1:
            n_to_1_num += 1
        elif len(src_bead) > 1 and len(tgt_bead) > 1:
            n_to_n_num += 1
        total_num += 1

print(f"Macro Averge STAR: {_1_to_1_num/total_num}")
print(f"Macro Averge STAR(Relax): {(_1_to_1_num + _1_to_n_num + n_to_1_num + n_to_n_num)/total_num}")
