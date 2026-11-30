@REM python -m src.training.train --model gcn_lstm --station pusa
@REM python -m src.training.train --model gcn_lstm --station najafgarh
@REM python -m src.training.train --model gcn_lstm --station vivek_vihar
@REM python -m src.training.train --model gcn_lstm --station dwarka_sector_8
@REM python -m src.training.train --model gat_lstm --station pusa
@REM python -m src.training.train --model gat_lstm --station najafgarh
@REM python -m src.training.train --model gat_lstm --station vivek_vihar
@REM python -m src.training.train --model gat_lstm --station dwarka_sector_8
@REM python -m src.training.train --model lstm --station pusa
@REM python -m src.training.train --model lstm --station najafgarh
@REM python -m src.training.train --model lstm --station vivek_vihar
@REM python -m src.training.train --model lstm --station dwarka_sector_8
python -m src.training.train --model gcn_lstm --station vivek_vihar --lr 0.001
python -m src.training.train --model gcn_lstm --station vivek_vihar --lr 0.0002
python -m src.training.train --model gcn_lstm --station vivek_vihar --dropout 0.0
python -m src.training.train --model gcn_lstm --station vivek_vihar --dropout 0.2
python -m src.training.train --model gcn_lstm --station vivek_vihar --dropout 0.3
python -m src.training.train --model gcn_lstm --station vivek_vihar --dropout 0.4
python -m src.training.train --model gcn_lstm --station vivek_vihar --lstm_layers 1
python -m src.training.train --model gcn_lstm --station vivek_vihar --lstm_layers 3
python -m src.training.train --model gcn_lstm --station vivek_vihar --lstm_layers 4