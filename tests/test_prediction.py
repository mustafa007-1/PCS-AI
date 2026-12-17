import pytest
import torch

from src.data_generator import DATASET, DataGenerator, load_dataset
from src.lstm_model import LSTMPredictor, _batch, prediction_errors, split_processes, train_model
from src.predictors import ExponentialAverage, RunningMean


def test_exponential_average_by_hand():
    # 10 -> .5*6+.5*10 = 8 -> .5*4+.5*8 = 6
    assert ExponentialAverage(0.5, 10).predict([6, 4]) == pytest.approx(6)
    assert ExponentialAverage(0.5, 10).predict([]) == 10
    assert ExponentialAverage(1, 10).predict([6, 4]) == 4


def test_running_mean_by_hand():
    assert RunningMean(10).predict([]) == 10
    assert RunningMean(10).predict([2, 4]) == 3


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_alpha_out_of_range_is_refused(alpha):
    with pytest.raises(ValueError):
        ExponentialAverage(alpha)


def test_errors_are_measured_only_where_history_exists():
    e = prediction_errors(RunningMean(99), [[10, 10, 16]])
    assert e == {"MAE": 3.0, "RMSE": pytest.approx(18 ** 0.5), "Bursts": 2}


def test_split_shares_no_process():
    parts = split_processes(list(range(600)))
    assert [len(p) for p in parts] == [420, 90, 90]
    assert sorted(sum(parts, [])) == list(range(600))


def test_padding_is_masked_out():
    x, y, mask = _batch([[10, 20, 30], [5, 6]], 0, 1)
    assert x.shape == (2, 2, 1)
    assert y[mask].tolist() == [20, 30, 6]


def test_the_model_cannot_look_ahead():
    net = LSTMPredictor.load().net
    a, b = torch.zeros(1, 5, 1), torch.zeros(1, 5, 1)
    b[0, 3:] = 5.0
    with torch.no_grad():
        assert torch.allclose(net(a)[0, :3], net(b)[0, :3])


def test_shipped_model_beats_the_exponential_average_on_unseen_processes():
    test = split_processes(list(load_dataset().bursts))[2]
    lstm = LSTMPredictor.load()
    ours = prediction_errors(lstm, test)["MAE"]
    assert ours < 0.92 * prediction_errors(ExponentialAverage(0.5, lstm.mean), test)["MAE"]
    assert ours < 0.95 * prediction_errors(RunningMean(lstm.mean), test)["MAE"]


def test_training_learns_and_the_file_round_trips(tmp_path):
    losses = []
    seqs = list(DataGenerator(0).generate(150).bursts)
    model = train_model(seqs, tmp_path / "m.pth", epochs=12, on_epoch=lambda *a: losses.append(a[2]))
    assert min(losses) < 0.8 * losses[0]
    again = LSTMPredictor.load(tmp_path / "m.pth")
    assert again.predict([8, 9, 12]) == pytest.approx(model.predict([8, 9, 12]))
    assert model.predict([]) == model.mean


def test_a_missing_model_says_how_to_make_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.lstm_model"):
        LSTMPredictor.load(tmp_path / "none.pth")


def test_shipped_dataset_is_valid():
    df = load_dataset(DATASET)
    assert len(df) == 600 and df.process_id.is_unique


def test_generator_is_repeatable_and_matches_the_dataset():
    a, b = (DataGenerator(7).generate(3000) for _ in range(2))
    assert a.equals(b)
    real, made = load_dataset().bursts.explode().astype(float), a.bursts.explode().astype(float)
    assert made.mean() == pytest.approx(real.mean(), rel=0.08)
    assert made.std() == pytest.approx(real.std(), rel=0.08)
    assert all(w[-1] == 0 for w in a.io_waits)


def test_dataset_round_trip_and_bad_files(tmp_path):
    df = DataGenerator(2).generate(10)
    path = DataGenerator.save_dataset(df, tmp_path / "d.json")
    assert load_dataset(path).equals(df)
    path.write_text('[{"process_id": 1, "arrival_time": 0, "bursts": [5, 0], "io_waits": [0, 0]}]')
    with pytest.raises(ValueError, match="Process 1"):
        load_dataset(path)
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "none.json")


@pytest.mark.parametrize("args", [dict(num_processes=0), dict(load=0), dict(load=-1)])
def test_invalid_generator_settings_are_refused(args):
    with pytest.raises(ValueError):
        DataGenerator(0).generate(**args)
