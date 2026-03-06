export CUDA_VISIBLE_DEVICES=1

mkdir -p ./log/EFormer/HK

model_name=EFormer
seq_len=96

TARGETS=(OT hvac ev heater oven refrigerator washing_machine)

for pred_len in 96
do
for beta in 0.1
do
for seed in 2020
do
for target in "${TARGETS[@]}"
do

python -u run.py \
  --time_feature_types HourOfDay DayOfWeek \
  --task_name long_term_forecast \
  --is_training 0 \
  --with_curve 0 \
  --root_path ./dataset/HK/ \
  --data_path HK.csv \
  --model_id HK_${target}_${seq_len}_${pred_len} \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len $seq_len \
  --pred_len $pred_len \
  --factor 3 \
  --enc_in 10 \
  --dec_in 10 \
  --c_out 10 \
  --des 'Exp' \
  --rda 8 \
  --rdb 1 \
  --ksize 5 \
  --beta $beta \
  --learning_rate 0.01 \
  --batch_size 16 \
  --train_epochs 20 \
  --num_workers 10 \
  --dropout 0.0 \
  --loss mse \
  --seed $seed \
  --target $target \
  --itr 1 | tee -a ./log/EFormer/HK/${target}_${seq_len}_${pred_len}.txt

done
done
done
done
