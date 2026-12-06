"""The four methods compared in the evaluation. Each returns (inpaint_fn, soft_blend)."""
from functools import partial
from .crop import crop_inpaint, full_inpaint

METHODS = ["lama", "sd_full", "sd_crop", "sd_crop_blend"]


def build_method(name, cfg, models=None):
    """models: dict cache so LaMa / SD are loaded once and reused across methods."""
    models = models if models is not None else {}
    sd = cfg["sd"]
    if name == "lama":
        if "lama" not in models:
            from .inpaint_lama import Lama
            l = cfg["lama"]
            models["lama"] = Lama(l["url"], l["path"], cfg["device"], l["max_side"])
        return models["lama"].inpaint, True
    if "sd" not in models:
        from .inpaint_sd import SDInpainter
        models["sd"] = SDInpainter(sd["model_id"], cfg["device"], sd["steps"], sd["guidance"],
                                   sd["prompt"], sd["negative_prompt"], cfg["seed"])
    model = models["sd"]
    if name == "sd_full":
        return partial(full_inpaint, inpaint_fn=model, work_res=sd["work_res"]), False
    if name in ("sd_crop", "sd_crop_blend"):
        fn = partial(crop_inpaint, inpaint_fn=model, work_res=sd["work_res"],
                     context=sd["context"], min_side=sd["min_crop"])
        return fn, name == "sd_crop_blend"       # blend = feathered alpha + colour matching
    raise ValueError(name)
