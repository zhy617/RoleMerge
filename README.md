<div align="center">

### Beyond Global Routing Aggregation: Phase-Aware Expert Merging for MoE Vision-Language Models

<p align="center"><img src="https://img.shields.io/badge/AAAI-2027-2f6fbb" alt="AAAI 2027"> <a href="https://arxiv.org/abs/2608.04454"><img src="https://img.shields.io/badge/arXiv-2608.04454-b31b1b.svg" alt="arXiv"></a></p>

Official implementation of **RoleMerge**, accepted by **AAAI 2027**.

Hongyu Zhang, Cheng Yan, Xiang Xia, Wuyang Zhang

</div>

---

## Framework

<div align="center">
  <img src="assets/fig_rolemerge_pipeline.png" alt="RoleMerge framework" width="95%">
</div>

RoleMerge performs training-free expert merging for MoE Vision-Language Models in three stages:

- **Phase-Normalized Role Profiling:** collect phase-separated routing traces (`image_tokens`, `question_tokens`, `answer_decode_tokens`) and normalize within each phase to form Routing Role Profiles (RRPs).
- **Answer-Aware Expert Grouping:** combine single-link expert–phase role dissimilarity with a signed answer-collision adjustment ($\lambda$) and greedily merge compatible experts into $K_\ell$ groups.
- **Joint Expert–Router Materialization:** merge expert parameters and their corresponding router entries using the same within-group weights to produce a compressed $K_\ell$-way MoE layer without retraining.

## Installation

Python 3.10 or newer is required:

```bash
# Core grouping & plan generation
python -m pip install -e .

# With PyTorch & Transformers for checkpoint merging
python -m pip install -e ".[merge]"
```

## Quick Start

> **Release Note:** Core RoleMerge grouping and checkpoint merging scripts are available now; profiling and evaluation scripts are being finalized and will be released shortly.

### DeepSeek-VL2 (Tiny / Small)

```bash
# 1. Build merge plan
python deepseek_vl2/merge/build_merge_plan.py \
  --profile-root <PROFILE_ROOT> \
  --config deepseek_vl2/configs/small_tcs.json \
  --output deepseek_small_plan.json

# 2. Apply merge plan and save compressed checkpoint
python deepseek_vl2/merge/apply_merge.py \
  --model-path deepseek-ai/deepseek-vl2-small \
  --plan deepseek_small_plan.json \
  --output-dir outputs/deepseek_vl2_small_merged
```

### Qwen3-VL-30B-A3B-Instruct

```bash
# 1. Build merge plan
python qwen3_vl/merge/build_merge_plan.py \
  --profile-root <PROFILE_ROOT> \
  --config qwen3_vl/configs/qwen3vl_tcs.json \
  --output qwen3vl_plan.json

# 2. Apply merge plan and save compressed checkpoint
python qwen3_vl/merge/apply_merge.py \
  --model-path Qwen/Qwen3-VL-30B-A3B-Instruct \
  --plan qwen3vl_plan.json \
  --output-dir outputs/qwen3_vl_30b_merged
```

## Citation

If you find this work useful for your research, please cite our paper:

```bibtex
@inproceedings{zhang2027rolemerge,
  title     = {Beyond Global Routing Aggregation: Phase-Aware Expert Merging for {MoE} Vision-Language Models},
  author    = {Hongyu Zhang and Cheng Yan and Xiang Xia and Wuyang Zhang},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```
