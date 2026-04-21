CUDA_VISIBLE_DEVICES=2 python -u ./inference.py \
--sampler aflops \
--model ./checkpoint/model.pth \
--input ./test/blur \
--output  results \
--device cuda \
