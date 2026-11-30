import optuna
from model_arena.pruning import optimize_complete


def test_replenishes_pruned_and_resumes(tmp_path):
    storage = f"sqlite:///{tmp_path}/study.db"
    study = optuna.create_study(study_name="X0", storage=storage,
                                sampler=optuna.samplers.TPESampler(seed=3, n_startup_trials=3))
    def objective(trial):
        x = trial.suggest_float("x", 0, 1)
        if trial.number in (1, 3, 7):
            raise optuna.TrialPruned()
        return x
    callback = lambda study, trial: None
    optimize_complete(study, objective, 6, callback)
    resumed = optuna.load_study(study_name="X0", storage=storage)
    optimize_complete(resumed, objective, 12, callback)
    optimize_complete(resumed, objective, 12, callback)
    assert len(resumed.trials) == 15
    assert sum(t.state == optuna.trial.TrialState.COMPLETE for t in resumed.trials) == 12
