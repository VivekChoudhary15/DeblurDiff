CUDA_VISIBLE_DEVICES=6 python -u ./inference.py \
--sampler aflops \
--model ./checkpoint/model.pth \
--input ./test/blur6 \
--output  results \
--device cuda \
