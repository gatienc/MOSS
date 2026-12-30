"""Top-level training configuration."""

from hydra_zen import make_config

## Top-Level Train Config

TrainConfig = make_config(
    defaults=[
        "_self_",
        {"logger": "wandb_jsonl"},
        {"trainer": "default"},
        {"paths": "default"},
        {"extras": "default"},
        # Bootstrap selections keep each group addressable to Hydra overrides. The recipe below
        # is the normal user-facing entry point and replaces these coupled research choices.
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
        {"experiment": "pastis_moss_lite"},
        # Operational choices are intentionally independent from the research recipe.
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
    task_name="train",
    tags=["dev"],
    train=True,
    test=True,
    # Sampler attributes of the post-fit flow test (the discrete flow recipes set the paper's);
    # validation keeps the module's.
    test_sampling={},
    ckpt_path=None,
    # Optional warm-start checkpoint for transfer learning (encoder / head weights only; ignored
    # when resuming a run with ``ckpt_path``).
    pretrained_ckpt_path=None,
    pretrained_scope="encoder_and_refine",
    # A resume keeps the checkpoint's run and W&B ids; false starts a new run from the weights.
    continue_run=True,
    seed=2324,
    wandb_debug=False,
    optimized_metric="val/miou_best",
    # Resolves both at Submitit sweeper setup and inside the task; see ``auto_run_label``.
    run_name="${auto_run_label:}",
    run_id="${new_run_id:}",
)
