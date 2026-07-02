"""Per-dataset KDM architecture configurations and shared constants."""

# Seeds used across all experiments (KDM and baselines) for fair comparison
SEEDS = [42, 43, 44, 45, 46]

DATASET_CONFIGS = {
    'heart_disease': {
        'architecture': 'dual_branch',
        # Architecture
        'dim_y_cont': 14,
        'dim_y_disc': 14,
        'n_comp_cont': 25,
        'n_comp_disc': 25,
        'n_comp_target': 35,
        # Training
        'epochs': 500,
        'batch_size': 32,
        'initial_lr': 3e-3,
        'early_stopping_patience': 25,
        'warmup_ratio': 0.1,
        # Regularization
        'l1_act': 1e-4,
        'l1_y': 2e-6,
        'l1_x': 5e-6,
        'l1_act_target': 2e-4,
        'l1_y_target': 1e-5,
        'l1_x_target': 5e-6,
    },
    'german_credit': {
        'architecture': 'dual_branch',
        # Architecture
        'dim_y_cont': 12,
        'dim_y_disc': 16,
        'n_comp_cont': 30,
        'n_comp_disc': 35,
        'n_comp_target': 40,
        # Training
        'epochs': 500,
        'batch_size': 32,
        'initial_lr': 3e-3,
        'early_stopping_patience': 25,
        'warmup_ratio': 0.1,
        # Regularization
        'l1_act': 1e-4,
        'l1_y': 2e-6,
        'l1_x': 5e-6,
        'l1_act_target': 2e-4,
        'l1_y_target': 1e-5,
        'l1_x_target': 5e-6,
    },
    'pima_diabetes': {
        'architecture': 'single_branch',
        # Architecture (no discrete branch) - tuned: dim_y 16->20, comp 30/25->40/35
        'dim_y_cont': 20,
        'n_comp_cont': 40,
        'n_comp_target': 35,
        # Training
        'epochs': 500,
        'batch_size': 32,
        'initial_lr': 3e-3,
        'early_stopping_patience': 30,
        'warmup_ratio': 0.1,
        # Regularization
        'l1_act': 1e-4,
        'l1_y': 2e-6,
        'l1_x': 5e-6,
        'l1_act_target': 2e-4,
        'l1_y_target': 1e-5,
        'l1_x_target': 5e-6,
    },
    'adult_income': {
        'architecture': 'dual_branch',
        # Architecture (scaled for large dataset)
        'dim_y_cont': 10,
        'dim_y_disc': 18,
        'n_comp_cont': 50,
        'n_comp_disc': 60,
        'n_comp_target': 70,
        # Training (adjusted for large dataset)
        'epochs': 300,
        'batch_size': 128,
        'initial_lr': 1e-3,
        'early_stopping_patience': 15,
        'warmup_ratio': 0.05,
        # Regularization (stronger for large dataset)
        'l1_act': 2e-4,
        'l1_y': 5e-6,
        'l1_x': 1e-5,
        'l1_act_target': 2e-4,
        'l1_y_target': 1e-5,
        'l1_x_target': 1e-5,
    },
    'australian_credit': {
        'architecture': 'dual_branch',
        # Architecture (similar to Heart Disease: 690 samples, 6 cont + 8 disc)
        'dim_y_cont': 12,
        'dim_y_disc': 14,
        'n_comp_cont': 25,
        'n_comp_disc': 30,
        'n_comp_target': 35,
        # Training
        'epochs': 500,
        'batch_size': 32,
        'initial_lr': 3e-3,
        'early_stopping_patience': 25,
        'warmup_ratio': 0.1,
        # Regularization
        'l1_act': 1e-4,
        'l1_y': 2e-6,
        'l1_x': 5e-6,
        'l1_act_target': 2e-4,
        'l1_y_target': 1e-5,
        'l1_x_target': 5e-6,
    },
    'crx': {
        'architecture': 'dual_branch',
        # 653 rows after dropping missing; 6 cont + 9 disc (like Australian Credit)
        'dim_y_cont': 12,
        'dim_y_disc': 14,
        'n_comp_cont': 25,
        'n_comp_disc': 30,
        'n_comp_target': 35,
        'epochs': 500,
        'batch_size': 32,
        'initial_lr': 3e-3,
        'early_stopping_patience': 25,
        'warmup_ratio': 0.1,
        'l1_act': 1e-4,
        'l1_y': 2e-6,
        'l1_x': 5e-6,
        'l1_act_target': 2e-4,
        'l1_y_target': 1e-5,
        'l1_x_target': 5e-6,
    },
    'auto_mpg': {
        'architecture': 'dual_branch',
        # 392 rows; 6 cont + 1 disc ('origin', 3 levels -> 3 one-hot dims)
        'dim_y_cont': 12,
        'dim_y_disc': 3,
        'n_comp_cont': 25,
        'n_comp_disc': 10,
        'n_comp_target': 35,
        'epochs': 500,
        'batch_size': 32,
        'initial_lr': 3e-3,
        'early_stopping_patience': 25,
        'warmup_ratio': 0.1,
        'l1_act': 1e-4,
        'l1_y': 2e-6,
        'l1_x': 5e-6,
        'l1_act_target': 2e-4,
        'l1_y_target': 1e-5,
        'l1_x_target': 5e-6,
    },
    'wine_quality': {
        'architecture': 'single_branch',
        # 6497 rows; 11 cont, 0 disc (scaled like Adult for the larger N)
        'dim_y_cont': 20,
        'n_comp_cont': 50,
        'n_comp_target': 60,
        'epochs': 300,
        'batch_size': 128,
        'initial_lr': 1e-3,
        'early_stopping_patience': 15,
        'warmup_ratio': 0.05,
        'l1_act': 2e-4,
        'l1_y': 5e-6,
        'l1_x': 1e-5,
        'l1_act_target': 2e-4,
        'l1_y_target': 1e-5,
        'l1_x_target': 1e-5,
    },
    'dermatology': {
        'architecture': 'dual_branch',
        # 358 rows after dropping missing Age; 1 cont (Age) + 33 one-hot disc; 6 classes
        'dim_y_cont': 6,
        'dim_y_disc': 16,
        'n_comp_cont': 20,
        'n_comp_disc': 40,
        'n_comp_target': 45,
        'epochs': 500,
        'batch_size': 32,
        'initial_lr': 3e-3,
        'early_stopping_patience': 25,
        'warmup_ratio': 0.1,
        'l1_act': 1e-4,
        'l1_y': 2e-6,
        'l1_x': 5e-6,
        'l1_act_target': 2e-4,
        'l1_y_target': 1e-5,
        'l1_x_target': 5e-6,
    },
}

# Baseline hyperparameter grids for tuning
BASELINE_GRIDS = {
    'MLP': {
        'hidden_layer_sizes': [(64, 32), (128, 64)],
        'alpha': [1e-4, 1e-3],
        'learning_rate_init': [1e-3, 3e-3],
    },
    'GradientBoosting': {
        'n_estimators': [100, 300],
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 1.0],
    },
    'RandomForest': {
        'n_estimators': [200, 500],
        'max_depth': [10, None],
        'min_samples_split': [2, 5],
    },
    'XGBoost': {
        'n_estimators': [100, 300],
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 1.0],
    },
    'LightGBM': {
        'n_estimators': [100, 300],
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1],
        'num_leaves': [31, 63],
    },
}

# Probabilistic baseline hyperparameters
PROBABILISTIC_CONFIGS = {
    'KDM_Flat': {
        'n_comp': 40,
        'epochs': 300,
        'batch_size': 32,
        'initial_lr': 3e-3,
        'early_stopping_patience': 25,
        'warmup_ratio': 0.1,
        'l1_act': 1e-4,
        'l1_y': 2e-6,
        'l1_x': 5e-6,
    },
    'MSPN': {
        'min_instances_slice': 20,
    },
    'SPBN': {
        'max_structure_time': 300,
    },
    'EiNet': {
        'depth': 3,
        'num_sums': 10,
        'num_leaves': 10,
        'num_repetitions': 5,
        'lr': 1e-3,
        'epochs': 100,
        'batch_size': 64,
    },
    'PFC': {
        'num_input_distributions': 10,
        'num_sums': 10,
        'num_repetitions': 5,
        'lr': 1e-3,
        'epochs': 100,
        'batch_size': 128,
        # 'depth' defaults to ~log2(num_vars) in the wrapper if omitted
    },
}
