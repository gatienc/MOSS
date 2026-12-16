"""Top-level evaluation configuration."""

from hydra_zen import make_config

## Top-Level Eval Config

EvalConfig = make_config(
    defaults=[
        "_self_",
        {"logger": "wandb_jsonl"},
        {"trainer": "default"},
        {"paths": "default"},
        {"extras": "default"},
        # Keep bootstrap selections in sync with train; recipes override them below.
        {"data": "pastis"},
        {"model": "moss_lite_pastis"},
        {"head": "direct"},
        {"loss": "cross_entropy"},
        {"callbacks": "default"},
        {"test_visualizer": "segmentation"},
        {"optimizer": "muon"},
        {"scheduler": "reduce_on_plateau"},
        {"warmup": None},
        {"joint_lite": None},
        {"kappa_scheduler": None},
        {"experiment": None},
        {"cluster": None},
        {"debug": None},
    ],
    data=None,
    model=None,
    head=None,
    loss=None,
    callbacks=None,
    test_visualizer=None,
    logger=None,
    trainer=None,
    paths=None,
    extras=None,
    optimizer=None,
    scheduler=None,
    wandb={"group": "supervised", "offline": False, "mode": None},
    submitit={"max_num_timeout": 3},
    task_name="eval",
    tags=["dev"],
    # Train-only experiment presets may disable post-fit test. Eval does not consume this key,
    # but it must accept the shared experiment config under Hydra structured mode.
    test=None,
    ckpt_path=None,
    # The recipe's flow test sampler (init arguments), as in the post-fit test.
    test_sampling={},
    # Init arguments that replace the checkpoint's and ``test_sampling``'s, e.g.
    # ``+model_overrides.sampling_steps=3``.
    model_overrides={},
    # The test runs ``samplings`` times, seeded ``seed``, ``seed + 1``, ...: the flow test samples
    # draw from the global RNG. Several samplings also log each test metric's mean and std.
    seed=2324,
    samplings=1,
    wandb_debug=False,
    # Unused by eval itself, but experiment presets set it at the global package and
    # EvalConfig must accept every key a preset writes (struct mode).
    optimized_metric=None,
    # Resolves both at Submitit sweeper setup and inside the task; see ``auto_run_label``.
    run_name="${auto_run_label:}",
    run_id="${new_run_id:}",
)
