"""Debug configuration definitions."""

from omegaconf import OmegaConf

## Debug Configs

# Plain dict merged at the global package (like the experiment configs), so `debug=fdr`
# composes on top of any preset for a self-contained offline CPU smoke run.
DebugFDRConfig = OmegaConf.create(
    {
        "task_name": "debug",
        "callbacks": None,
        "test_visualizer": None,
        "logger": None,
        "extras": {"enforce_tags": False},
        "trainer": {
            "max_epochs": 1,
            "fast_dev_run": True,
            "accelerator": "cpu",
            # CPU autocast breaks smart_forward's pad masking (fp32 buffer vs bf16 conv output).
            "precision": "32-true",
            "detect_anomaly": True,
        },
        "data": {"num_workers": 0, "pin_memory": False},
        "model": {"compile": False},
    }
)
