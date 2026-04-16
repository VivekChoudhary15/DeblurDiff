CUDA_VISIBLE_DEVICES=7 python -u inference.py \
--model ./checkpoint/model.pth \
--input  test/blur0/ \
--output  results/ \
--deepcache \
--cache_interval 3 \
--cache_branch_id 0 \
--device cuda

# Expected logs:
# loaded model checkpoint: ./checkpoint/model.pth
# DeepCache enabled at inference runtime: interval=3, branch=0
# DeepCache runtime summary: ...
