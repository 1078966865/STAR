from bertalign import Bertalign
from comet import load_from_checkpoint
import sacrebleu
import json
import re
from wtpsplit import SaT

src_lang = "it"
tgt_lang = "zh"
file_path = "/home/ycdong/zz/outputs/it-zh/llama_soupsft.json"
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

for file_line in file_lines:

    file_json = json.loads(file_line)
    src = extract(file_json["prompt"])
    tgt = extract(file_json["predict"])
    ref = extract(file_json["label"])
    bleu_sys.append(tgt)
    bleu_ref[0].append(ref)
    src = split_sents(src)
    tgt = split_sents(tgt)
    ref = split_sents(ref)
    # src_lang = detect_src(file_json["prompt"])
    # tgt_lang = detect_tgt(file_json["prompt"])
    aligner1 = Bertalign(src, tgt, src_lang=src_lang, tgt_lang=tgt_lang, is_split=True, quiet=True)
    align_src_tgt = aligner1.align_sents()
    aligner2 = Bertalign(src, ref, src_lang=src_lang, tgt_lang=tgt_lang, is_split=True, quiet=True)
    align_src_ref = aligner2.align_sents()


    merged_alignments = merge_alignments_with_overlap(align_src_tgt, align_src_ref, overlap_threshold=0.5)
    aligner1.result = sorted([[src,hyp] for src,hyp,ref in merged_alignments], key=lambda x: x[0])
    aligner2.result = sorted([[src,ref] for src,hyp,ref in merged_alignments], key=lambda x: x[0])

    src_list = aligner1.get_aligned_src_sents()
    tgt_list = aligner1.get_aligned_tgt_sents()
    ref_list = aligner2.get_aligned_tgt_sents()
    context_aware_aligned_sents = []

    for i in range(2, len(src_list)):
        s_prev_2, s_prev_1, s_curr = src_list[i - 2], src_list[i - 1], src_list[i]
        h_prev_2, h_prev_1, h_curr = ref_list[i - 2], ref_list[i - 1], tgt_list[i]
        r_prev_2, r_prev_1, r_curr = ref_list[i - 2], ref_list[i - 1], ref_list[i]

        if all(x not in ("", None) for x in (s_prev_2, s_prev_1, s_curr, h_prev_2, h_prev_1, h_curr, r_prev_2, r_prev_1, r_curr)):
            context_src = f"{s_prev_2} \\n{s_prev_1} </s> {s_curr}"
            context_hyp = f"{h_prev_2} \\n{h_prev_1} </s> {h_curr}"
            context_ref = f"{r_prev_2} \\n{r_prev_1} </s> {r_curr}"
            context_aware_aligned_sents.append({
                "src": context_src,
                "mt": context_hyp,
                "ref": context_ref,
            })

    d_comet_items.extend(context_aware_aligned_sents)
model_path = "/home/ycdong/comet/wmt22-comet-da/checkpoints/model.ckpt"
model = load_from_checkpoint(model_path)
model.enable_context()
if tgt_lang == "zh":
    bleu = sacrebleu.corpus_bleu(bleu_sys, bleu_ref, tokenize="zh")
else:
    bleu = sacrebleu.corpus_bleu(bleu_sys, bleu_ref)
print(bleu)
model_output = model.predict(d_comet_items, batch_size=8, gpus=1)
print(model_output.system_score)  # system-level score