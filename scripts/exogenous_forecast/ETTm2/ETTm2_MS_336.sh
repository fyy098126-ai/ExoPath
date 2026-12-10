export CUDA_VISIBLE_DEVICES=0 

 python -u run.py --task_name long_term_forecast --is_training 1 --root_path ../Time-Series-Library/dataset/ETT-small/ --data_path ETTm2.csv --data ETTm2 --model  ExoPath --model_id ETTm2_MS_96_336 --features MS --seq_len 96 --label_len 48 --pred_len 336 --enc_in 7 --dec_in 7 --c_out 1 --learning_rate 0.0003167333233765643 --lradj cos_warmup --patience 7 --d_model 16 --d_ff 64 --r 32 --batch_size 8 --dropout 0.15000000000000002 --dbloss_alpha 0.8 --dbloss_beta 0.55 --weight_decay 0.0  --train_epochs 30 --use_dbloss 1 --des exp --gpu 0 --use_gpu 1 --seed 2025
