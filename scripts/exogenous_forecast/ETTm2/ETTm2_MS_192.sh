export CUDA_VISIBLE_DEVICES=0 

python -u run.py --task_name long_term_forecast --is_training 1 --root_path ../Time-Series-Library/dataset/ETT-small/ --data_path ETTm2.csv --data ETTm2 --model XGate_Omni --model_id ETTm2_MS_96_192 --features MS --seq_len 96 --label_len 48 --pred_len 192 --enc_in 7 --dec_in 7 --c_out 1 --learning_rate 0.006082500706486549 --lradj cosine --patience 7 --d_model 48 --t_ff 0 --num_groups 6 --batch_size 128 --dropout 0.1 --dbloss_alpha 0.55 --dbloss_beta 0.55 --weight_decay 0.0 --train_epochs 30 --use_dbloss 1 --des exp --gpu 0 --use_gpu 1 --seed 2021
