CUDA_VISIBLE_DEVICES=2 python -u ./FP16/inference.py \
--model ./checkpoint/model_fp16.pth \
--input ./test_images/blur \
--output  results/fp16 \
--device cuda \
