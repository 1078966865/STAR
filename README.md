Official Code for STAR: Sentence Translation Alignment Rate for Document-level Machine Translation.

Our code is based on these repositories:

ALMA(Xu et al.,2024) https://github.com/fe1ixxu/ALMA

ms-swift==3.10 https://github.com/modelscope/ms-swift

bertalign https://github.com/bfsujason/bertalign
# Installation
```
pip install ms-swift==4.53.3
pip install -e .
cd bertalign
python setup.py
```
# Usage

For testing d-COMET results only, run `metric_scripts/dCOMET.py`.
For test STAR only, run `metric_scripts/star.py`.

Our training code is coming soon.
