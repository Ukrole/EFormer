export CUDA_VISIBLE_DEVICES=1

if [ ! -d "./log" ]; then
    mkdir ./log
fi

if [ ! -d "./log/EFormer" ]; then
    mkdir ./log/EFormer
fi

if [ ! -d "./log/EFormer/HK" ]; then
    mkdir ./log/EFormer/HK
fi
model_name=EFormer

seq_len=96

for pred_len in 96 192
do
for seed in 2020
do
python -u run.py \
  --time_feature_types HourOfDay DayOfWeek \
  --task_name long_term_forecast \
  --is_training 1 \
  --with_curve 0 \
  --root_path ./dataset/HK/ \
  --data_path HK.csv \
  --model_id HK_$seq_len'_'$pred_len \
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
  --learning_rate 0.01 \
  --batch_size 16 \
  --train_epochs 20 \
  --num_workers 10 \
  --dropout 0.0 \
  --loss mse \
  --seed $seed \
  --itr 1 | tee -a ./log/EFormer/HK/$seq_len'_'$pred_len.txt
done
done

for pred_len in 336 720
do
for seed in 2020
do
python -u run.py \
  --time_feature_types HourOfDay DayOfWeek SeasonOfYear \
  --task_name long_term_forecast \
  --is_training 1 \
  --with_curve 0 \
  --root_path ./dataset/HK/ \
  --data_path HK.csv \
  --model_id HK_$seq_len'_'$pred_len \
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
  --learning_rate 0.01 \
  --batch_size 16 \
  --train_epochs 20 \
  --num_workers 10 \
  --dropout 0.0 \
  --loss mse \
  --seed $seed \
  --itr 1 | tee -a ./log/EFormer/HK/$seq_len'_'$pred_len.txt
done
done
