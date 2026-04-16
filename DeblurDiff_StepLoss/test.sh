CUDA_VISIBLE_DEVICES=1 python -u inference.py \
--model ./checkpoint/model.pth \
--input ./test/blur1 \
--output  ./results \
--device cuda \
--steps 20 \

