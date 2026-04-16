CUDA_VISIBLE_DEVICES=6 python -u inference.py \
--model ./checkpoint/model.pth \
--input ./test/blur1 \
--output  results \
--device cuda \
--precision fp16 \
